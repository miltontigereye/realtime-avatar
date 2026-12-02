"""Pipelined output: pixel packing, GPU->CPU copy and FFmpeg submission run on a worker thread
and side CUDA stream, overlapping the next chunk's DiT. The render loop only snapshots the
decoded chunk on the GPU (a device copy ordered after the producing stream), so later renders
cannot overwrite it. Errors in the worker are raised on the next push or on close."""
from __future__ import annotations

import queue
import threading
import time

import numpy as np
import torch


class AsyncMux:
    def __init__(self, mux, depth: int = 2):
        self.mux = mux
        self.items = queue.Queue(maxsize=depth)
        self.stream = torch.cuda.Stream()
        self.error = None
        self.stats = {'push_seconds': [], 'enqueue_wait_seconds': [], 'chunks': 0}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            item = self.items.get()
            if item is None:
                return
            video, samples, frames, ready = item
            try:
                ready.synchronize()
                t = time.perf_counter()
                with torch.cuda.stream(self.stream):
                    self.mux.push(video, samples, frames)
                self.stats['push_seconds'].append(time.perf_counter() - t)
                self.stats['chunks'] += 1
            except Exception as error:  # surfaced on the render thread
                self.error = error
                return

    def push(self, video, samples, frames):
        if self.error is not None:
            raise RuntimeError('async muxer failed') from self.error
        produced = torch.cuda.Event()
        produced.record()
        with torch.cuda.stream(self.stream):
            self.stream.wait_event(produced)
            snapshot = video.clone() if video.is_cuda else video.clone()
            ready = torch.cuda.Event()
            ready.record(self.stream)
        if video.is_cuda:
            video.record_stream(self.stream)
        t = time.perf_counter()
        self.items.put((snapshot, np.array(samples, copy=True), frames, ready))
        self.stats['enqueue_wait_seconds'].append(time.perf_counter() - t)

    def close(self, cancel=False):
        self.items.put(None)
        self.thread.join()
        self.mux.close(cancel=cancel)
        if self.error is not None and not cancel:
            raise RuntimeError('async muxer failed') from self.error

    def summary(self):
        p = np.array(self.stats['push_seconds'] or [0.0]); w = np.array(self.stats['enqueue_wait_seconds'] or [0.0])
        return {'chunks': self.stats['chunks'], 'push_ms_p50': float(np.percentile(p, 50) * 1000),
                'push_ms_max': float(p.max() * 1000), 'enqueue_wait_ms_p50': float(np.percentile(w, 50) * 1000),
                'enqueue_wait_ms_max': float(w.max() * 1000)}
