#!/usr/bin/env python3
"""Production Dual-Mac Bare-Metal Metal 4.1 + 4-Rail TB5 RDMA HTTP Server for MiMo-V2.6-Pro-MOPD.

Features:
- Custom C++20/Metal 4.1 TP=2 engine (libmimo_pro_metal.dylib + 2-Bank Split-Queue + 4-Rail TB5 RDMA)
- Lossless 5-layer Rank-0 DFlash (Q4_0/Q8_0 block-8 parallel drafter, ZERO RDMA) + Bayes-Martingale c1/c4 Pruner
- Dynamic continuous-batching c2..c4 multi-slot batched decode
- Exact Dual-Mac Prefix Cache (10L Full KV + 60L SWA + 5L DFlash KV)
- OpenAI /v1/chat/completions (SSE & non-streaming, reasoning, tool_calls) + Anthropic /v1/messages + /v1/models + /health
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import ctypes
import json
import os
import queue
import re
import signal
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer


STOP_IDS = {151643, 151645, 151672}
TOK_THINK_OPEN = 151667
TOK_THINK_CLOSE = 151668


def parse_mimo_tool_calls(text: str) -> tuple[str, List[Dict[str, Any]]]:
    """Parse MiMo-V2.6 <tool_call><function=name><parameter=k>v</parameter></function></tool_call> blocks."""
    if "<tool_call>" not in text:
        return text, []
    calls: List[Dict[str, Any]] = []
    cleaned = text
    for m in re.finditer(r"<tool_call>\s*<function=([^>\s]+)\s*>(.*?)</function>\s*</tool_call>", text, re.DOTALL):
        fn_name = m.group(1).strip()
        body = m.group(2)
        params: Dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", body, re.DOTALL):
            k = pm.group(1).strip()
            v = pm.group(2).strip()
            try:
                params[k] = json.loads(v)
            except Exception:
                params[k] = v
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:16]}",
            "type": "function",
            "function": {"name": fn_name, "arguments": json.dumps(params, ensure_ascii=False)},
        })
    if calls:
        cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL).strip()
    return cleaned, calls


class MimoMetalLib:
    def __init__(self, dylib_path: str, model_dir: str, metallib_path: str,
                 peer_ip: str = "192.168.0.1", rdma_port: int = 52564,
                 devs: tuple[str, str, str, str] = ("rdma_en13", "rdma_en4", "rdma_en3", "rdma_en2"),
                 max_ctx: int = 1048576, load_dflash: bool = True):
        self.lib = ctypes.CDLL(dylib_path)

        self.lib.mimo_pro_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_char_p, ctypes.c_uint16,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_uint32, ctypes.c_int32,
        ]
        self.lib.mimo_pro_create.restype = ctypes.c_void_p

        self.lib.mimo_pro_destroy.argtypes = [ctypes.c_void_p]
        self.lib.mimo_pro_destroy.restype = None

        self.lib.mimo_pro_slot_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.c_float, ctypes.c_int32, ctypes.c_float, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.mimo_pro_slot_prefill.restype = ctypes.c_int32

        self.lib.mimo_pro_slot_save_prefix.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.lib.mimo_pro_slot_save_prefix.restype = None

        self.lib.mimo_pro_slot_release.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        self.lib.mimo_pro_slot_release.restype = None

        self.lib.mimo_pro_step_c1.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.mimo_pro_step_c1.restype = ctypes.c_int32

        self.lib.mimo_pro_step_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.mimo_pro_step_batch.restype = ctypes.c_int32

        self.lib.mimo_pro_get_dflash_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ]
        self.lib.mimo_pro_get_dflash_stats.restype = None

        self.handle = self.lib.mimo_pro_create(
            model_dir.encode("utf-8"),
            metallib_path.encode("utf-8"),
            ctypes.c_int32(0), ctypes.c_int32(2),
            peer_ip.encode("utf-8"), ctypes.c_uint16(rdma_port),
            devs[0].encode("utf-8"), devs[1].encode("utf-8"),
            devs[2].encode("utf-8"), devs[3].encode("utf-8"),
            ctypes.c_uint32(max_ctx),
            ctypes.c_int32(1 if load_dflash else 0),
        )
        if not self.handle:
            raise RuntimeError("mimo_pro_create failed!")

    def stats(self) -> Dict[str, Any]:
        c, p, a, e = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
        if self.handle:
            self.lib.mimo_pro_get_dflash_stats(
                self.handle, ctypes.byref(c), ctypes.byref(p), ctypes.byref(a), ctypes.byref(e)
            )
        return {
            "cycles": c.value,
            "proposed": p.value,
            "accepted": a.value,
            "emitted": e.value,
            "mean_emit": round(e.value / c.value, 3) if c.value else 0.0,
            "accept_pct": round(100.0 * a.value / p.value, 2) if p.value else 0.0,
        }

    def close(self):
        if self.handle:
            self.lib.mimo_pro_destroy(self.handle)
            self.handle = None


@dataclass
class ActiveReq:
    req_id: str
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_k: int
    top_p: float
    seed: int
    starts_in_think: bool
    loop: asyncio.AbstractEventLoop
    out_q: asyncio.Queue
    slot: int = -1
    cached_tokens: int = 0
    gen_count: int = 0
    finished: bool = False
    finish_reason: str = "length"


class Scheduler:
    MAX_SLOTS = 8

    def __init__(self, engine: MimoMetalLib, model_name: str):
        self.engine = engine
        self.model_name = model_name
        self.pending: queue.Queue[ActiveReq] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = threading.Thread(target=self._run_loop, daemon=True)
        self.worker.start()

    def submit(self, req: ActiveReq):
        self.pending.put(req)

    def stop(self):
        self.stop_event.set()
        self.worker.join(timeout=10.0)

    def _emit_token(self, req: ActiveReq, tok_id: int) -> bool:
        if tok_id in STOP_IDS:
            req.finished = True
            req.finish_reason = "stop"
            return True
        req.gen_count += 1
        req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("tok", tok_id))
        if req.gen_count >= req.max_tokens:
            req.finished = True
            req.finish_reason = "length"
            return True
        return False

    def _finish_req(self, req: ActiveReq, active_map: Dict[int, ActiveReq]):
        if req.slot >= 0:
            self.engine.lib.mimo_pro_slot_release(self.engine.handle, req.slot)
            active_map.pop(req.slot, None)
            req.slot = -1
        usage = {
            "prompt_tokens": len(req.prompt_ids),
            "completion_tokens": req.gen_count,
            "total_tokens": len(req.prompt_ids) + req.gen_count,
            "prompt_tokens_details": {"cached_tokens": req.cached_tokens},
        }
        req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("done", (req.finish_reason, usage)))

    def _admit_pending(self, active: Dict[int, ActiveReq]):
        while len(active) < self.MAX_SLOTS:
            try:
                req = self.pending.get_nowait()
            except queue.Empty:
                break
            free_slot = next(s for s in range(self.MAX_SLOTS) if s not in active)
            req.slot = free_slot
            arr = (ctypes.c_int32 * len(req.prompt_ids))(*req.prompt_ids)
            cached = ctypes.c_uint32(0)
            pf_ms = ctypes.c_double(0.0)
            first_tok = ctypes.c_int32(0)
            rc = self.engine.lib.mimo_pro_slot_prefill(
                self.engine.handle, free_slot, arr, len(req.prompt_ids),
                ctypes.c_float(req.temperature), ctypes.c_int32(req.top_k),
                ctypes.c_float(req.top_p), ctypes.c_uint64(req.seed),
                ctypes.byref(cached), ctypes.byref(pf_ms), ctypes.byref(first_tok),
            )
            if rc != 0:
                req.finished = True
                req.finish_reason = "length"
                req.slot = -1
                req.loop.call_soon_threadsafe(req.out_q.put_nowait, ("err", f"prefill error rc={rc}"))
                continue
            req.cached_tokens = cached.value
            active[free_slot] = req
            finished_early = self._emit_token(req, first_tok.value)
            # Emit-before-save TTFT: stream first token immediately before saving prefix snapshot!
            if len(req.prompt_ids) >= 256:
                self.engine.lib.mimo_pro_slot_save_prefix(self.engine.handle, free_slot)
            if finished_early:
                self._finish_req(req, active)

    def _run_loop(self):
        active: Dict[int, ActiveReq] = {}
        out_c1 = (ctypes.c_int32 * 8)()
        cnt_c1 = ctypes.c_int32(0)
        slot_arr = (ctypes.c_int32 * self.MAX_SLOTS)()
        out_batch = (ctypes.c_int32 * (self.MAX_SLOTS * 8))()
        cnt_batch = (ctypes.c_int32 * self.MAX_SLOTS)()

        while not self.stop_event.is_set():
            if not active:
                try:
                    first = self.pending.get(timeout=0.02)
                except queue.Empty:
                    continue
                self.pending.put(first)
                # Brief micro-coalesce (1ms) so concurrent bursts batch cleanly
                time.sleep(0.001)

            self._admit_pending(active)
            if not active:
                continue

            if len(active) == 1:
                slot, req = next(iter(active.items()))
                rem = req.max_tokens - req.gen_count
                rc = self.engine.lib.mimo_pro_step_c1(
                    self.engine.handle, slot, rem, out_c1, ctypes.byref(cnt_c1)
                )
                if rc != 0:
                    req.finished = True
                    req.finish_reason = "length"
                    self._finish_req(req, active)
                    continue
                for i in range(cnt_c1.value):
                    if self._emit_token(req, out_c1[i]):
                        self._finish_req(req, active)
                        break
            else:
                slots = sorted(active.keys())
                B = len(slots)
                for i, s in enumerate(slots):
                    slot_arr[i] = s
                rc = self.engine.lib.mimo_pro_step_batch(
                    self.engine.handle, slot_arr, B, out_batch, cnt_batch
                )
                if rc != 0:
                    for s in list(slots):
                        req = active[s]
                        req.finished = True
                        req.finish_reason = "length"
                        self._finish_req(req, active)
                    continue
                for i, s in enumerate(slots):
                    req = active[s]
                    for j in range(cnt_batch[i]):
                        if self._emit_token(req, out_batch[i * 8 + j]):
                            self._finish_req(req, active)
                            break


class IncrementalThinkDecoder:
    def __init__(self, tok: Any, starts_in_think: bool):
        self.tok = tok
        self.in_think = starts_in_think
        self.think_ids: List[int] = []
        self.content_ids: List[int] = []
        self.think_text = ""
        self.content_text = ""

    def push(self, tok_id: int) -> tuple[str, str]:
        if tok_id == TOK_THINK_OPEN:
            self.in_think = True
            return "", ""
        if tok_id == TOK_THINK_CLOSE:
            self.in_think = False
            return "", ""
        if self.in_think:
            self.think_ids.append(tok_id)
            full = self.tok.decode(self.think_ids, skip_special_tokens=True)
            delta = full[len(self.think_text):]
            self.think_text = full
            return delta, ""
        else:
            self.content_ids.append(tok_id)
            full = self.tok.decode(self.content_ids, skip_special_tokens=True)
            delta = full[len(self.content_text):]
            self.content_text = full
            return "", delta


def create_app(model_dir: str, dylib_path: str, metallib_path: str,
               peer_ip: str, rdma_port: int, devs: tuple[str, str, str, str],
               max_ctx: int, load_dflash: bool, model_name: str) -> FastAPI:
    state: Dict[str, Any] = {}

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load AutoTokenizer in parallel with Dual-Mac C++ engine init so RDMA port binds immediately
        # and tokenizer load (~12s for 256K vocab) is 100% hidden behind the 35s weight load!
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            tok_fut = pool.submit(AutoTokenizer.from_pretrained, model_dir, trust_remote_code=True)
            eng = MimoMetalLib(dylib_path, model_dir, metallib_path,
                               peer_ip=peer_ip, rdma_port=rdma_port, devs=devs,
                               max_ctx=max_ctx, load_dflash=load_dflash)
            tok = tok_fut.result()
        sched = Scheduler(eng, model_name)
        state["tok"] = tok
        state["eng"] = eng
        state["sched"] = sched
        state["model_name"] = model_name
        state["model_dir"] = model_dir
        yield
        sched.stop()
        eng.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok", "engine": "mimo-pro-metal", "dflash": state["eng"].stats()}

    @app.get("/stats")
    async def stats():
        return {"engine": "mimo-pro-metal", "dflash": state["eng"].stats()}

    @app.get("/v1/models")
    async def list_models():
        return {
            "object": "list",
            "data": [
                {"id": state["model_name"], "object": "model", "owned_by": "mimo-pro-metal"},
                {"id": state["model_dir"], "object": "model", "owned_by": "mimo-pro-metal"},
            ],
        }

    def format_messages(messages: List[Dict[str, Any]], chat_template_kwargs: Optional[Dict[str, Any]],
                        tools: Optional[List[Any]]) -> tuple[List[int], bool]:
        tok = state["tok"]
        norm_msgs = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                parts = []
                for p in content:
                    if isinstance(p, dict) and p.get("type") == "text":
                        parts.append(p.get("text", ""))
                    elif isinstance(p, str):
                        parts.append(p)
                content = "".join(parts)
            norm_msgs.append({"role": role, "content": content})
        kw = dict(chat_template_kwargs or {})
        enable_thinking = kw.pop("enable_thinking", False)
        if tools:
            kw["tools"] = tools
        prompt_str = tok.apply_chat_template(
            norm_msgs, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking, **kw
        )
        ids = tok.encode(prompt_str, add_special_tokens=False)
        starts_in_think = (len(ids) > 0 and ids[-1] == TOK_THINK_OPEN)
        return ids, starts_in_think

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        if not messages:
            raise HTTPException(status_code=400, detail="messages required")
        max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 2048)
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95 if temperature > 0 else 1.0))
        top_k = int(body.get("top_k", 0))
        seed = int(body.get("seed") or (time.time_ns() & 0xFFFFFFFFFFFF))
        stream = bool(body.get("stream", False))
        model_id = body.get("model") or state["model_name"]

        prompt_ids, starts_in_think = format_messages(
            messages, body.get("chat_template_kwargs"), body.get("tools")
        )
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        req_id = f"chatcmpl-{uuid.uuid4().hex[:20]}"
        req = ActiveReq(
            req_id=req_id, prompt_ids=prompt_ids, max_tokens=max_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p, seed=seed,
            starts_in_think=starts_in_think, loop=loop, out_q=q,
        )
        state["sched"].submit(req)

        if not stream:
            dec = IncrementalThinkDecoder(state["tok"], starts_in_think)
            finish_reason = "length"
            usage = {}
            while True:
                kind, payload = await q.get()
                if kind == "tok":
                    dec.push(payload)
                elif kind == "done":
                    finish_reason, usage = payload
                    break
                elif kind == "err":
                    raise HTTPException(status_code=500, detail=str(payload))
            cleaned_content, tool_calls = parse_mimo_tool_calls(dec.content_text)
            msg: Dict[str, Any] = {"role": "assistant", "content": cleaned_content or (None if tool_calls else "")}
            if tool_calls:
                msg["tool_calls"] = tool_calls
                finish_reason = "tool_calls"
            if dec.think_text:
                msg["reasoning_content"] = dec.think_text
            return JSONResponse({
                "id": req_id, "object": "chat.completion", "created": int(time.time()),
                "model": model_id,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": usage,
            })

        async def sse_gen():
            dec = IncrementalThinkDecoder(state["tok"], starts_in_think)
            created = int(time.time())
            first = True
            while True:
                kind, payload = await q.get()
                if kind == "tok":
                    dr, dc = dec.push(payload)
                    delta: Dict[str, Any] = {}
                    if first:
                        delta["role"] = "assistant"
                        first = False
                    if dr:
                        delta["reasoning_content"] = dr
                    if dc:
                        delta["content"] = dc
                    if delta:
                        chunk = {
                            "id": req_id, "object": "chat.completion.chunk",
                            "created": created, "model": model_id,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                elif kind == "done":
                    finish_reason, usage = payload
                    chunk = {
                        "id": req_id, "object": "chat.completion.chunk",
                        "created": created, "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": usage,
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    yield "data: [DONE]\n\n"
                    break
                elif kind == "err":
                    yield f"data: {json.dumps({'error': str(payload)})}\n\n"
                    break

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request):
        body = await request.json()
        msgs = []
        sys_txt = body.get("system")
        if isinstance(sys_txt, str) and sys_txt:
            msgs.append({"role": "system", "content": sys_txt})
        elif isinstance(sys_txt, list):
            msgs.append({"role": "system", "content": "".join(p.get("text", "") for p in sys_txt if isinstance(p, dict))})
        for m in body.get("messages") or []:
            msgs.append(m)
        max_tokens = int(body.get("max_tokens", 1024))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95 if temperature > 0 else 1.0))
        top_k = int(body.get("top_k", 0))
        model_id = body.get("model") or state["model_name"]
        enable_thinking = bool(body.get("thinking", {}).get("type") == "enabled")

        stream = bool(body.get("stream", False))
        prompt_ids, starts_in_think = format_messages(msgs, {"enable_thinking": enable_thinking}, None)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        req_id = f"msg_{uuid.uuid4().hex[:20]}"
        req = ActiveReq(
            req_id=req_id, prompt_ids=prompt_ids, max_tokens=max_tokens,
            temperature=temperature, top_k=top_k, top_p=top_p,
            seed=(time.time_ns() & 0xFFFFFFFFFFFF),
            starts_in_think=starts_in_think, loop=loop, out_q=q,
        )
        state["sched"].submit(req)

        if stream:
            async def anth_sse():
                dec = IncrementalThinkDecoder(state["tok"], starts_in_think)
                yield f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': req_id, 'type': 'message', 'role': 'assistant', 'model': model_id, 'content': [], 'usage': {'input_tokens': len(prompt_ids), 'output_tokens': 0}}})}\n\n"
                yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
                finish_reason = "length"
                usage: Dict[str, Any] = {}
                while True:
                    kind, payload = await q.get()
                    if kind == "tok":
                        _, dc = dec.push(payload)
                        if dc:
                            ev = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": dc}}
                            yield f"event: content_block_delta\ndata: {json.dumps(ev)}\n\n"
                    elif kind == "done":
                        finish_reason, usage = payload
                        break
                    elif kind == "err":
                        yield f"event: error\ndata: {json.dumps({'type': 'error', 'error': {'message': str(payload)}})}\n\n"
                        return
                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': 0})}\n\n"
                stop_r = "end_turn" if finish_reason == "stop" else "max_tokens"
                yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': stop_r}, 'usage': {'output_tokens': usage.get('completion_tokens', 0)}})}\n\n"
                yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"
            return StreamingResponse(anth_sse(), media_type="text/event-stream")

        dec = IncrementalThinkDecoder(state["tok"], starts_in_think)
        finish_reason = "length"
        usage = {}
        while True:
            kind, payload = await q.get()
            if kind == "tok":
                dec.push(payload)
            elif kind == "done":
                finish_reason, usage = payload
                break
            elif kind == "err":
                raise HTTPException(status_code=500, detail=str(payload))
        blocks = []
        if dec.think_text:
            blocks.append({"type": "thinking", "thinking": dec.think_text})
        blocks.append({"type": "text", "text": dec.content_text})
        return JSONResponse({
            "id": req_id, "type": "message", "role": "assistant", "model": model_id,
            "content": blocks,
            "stop_reason": "end_turn" if finish_reason == "stop" else "max_tokens",
            "usage": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)},
        })

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", os.path.expanduser("~/models/MiMo-V2.6-Pro-MOPD")))
    ap.add_argument("--model-name", default="mimo-v2.6-pro")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8124)
    ap.add_argument("--max-ctx", type=int, default=1048576)
    ap.add_argument("--peer-ip", default="192.168.0.1")
    ap.add_argument("--rdma-port", type=int, default=52564)
    ap.add_argument("--dev0", default="rdma_en13")
    ap.add_argument("--dev1", default="rdma_en4")
    ap.add_argument("--dev2", default="rdma_en3")
    ap.add_argument("--dev3", default="rdma_en2")
    ap.add_argument("--no-dflash", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    app = create_app(
        model_dir=args.model_dir,
        dylib_path=str(here / "build" / "libmimo_pro_metal.dylib"),
        metallib_path=str(here / "build" / "mimo_pro.metallib"),
        peer_ip=args.peer_ip,
        rdma_port=args.rdma_port,
        devs=(args.dev0, args.dev1, args.dev2, args.dev3),
        max_ctx=args.max_ctx,
        load_dflash=not args.no_dflash,
        model_name=args.model_name,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
