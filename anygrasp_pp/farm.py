"""Run a function on many inputs, one process each with a time limit.

multiprocessing.Pool waits forever for a worker that died. Here a crash or a hang costs only its own input.
"""
import multiprocessing as mp
import queue
import time


def _call(f, x, out, i):
    out.put((i, f(x)))


def run(f, xs, jobs, limit=1500):
    """Yields (x, result, None) as they finish, or (x, None, reason) if the process crashed or ran out of time [s]."""
    ctx = mp.get_context("fork")
    out = ctx.Queue()
    todo, live, done = list(range(len(xs)))[::-1], {}, set()

    def finished(wait):
        while True:
            try:
                i, r = out.get(timeout=wait)
            except queue.Empty:
                return
            if i in live:
                live.pop(i)[0].join(5)
            if i not in done:
                done.add(i)
                yield xs[i], r, None

    while len(done) < len(xs):
        while todo and len(live) < jobs:
            i = todo.pop()
            p = ctx.Process(target=_call, args=(f, xs[i], out, i), daemon=True)
            p.start()
            live[i] = p, time.time()
        yield from finished(0.3)
        for i, (p, t) in list(live.items()):
            late = time.time() - t > limit
            if late:
                p.kill()
                p.join()
            if late or not p.is_alive():
                yield from finished(0.5)              # its result may still be on the way
                if i in live:
                    live.pop(i)
                    done.add(i)
                    yield xs[i], None, "too slow" if late else f"died with exit code {p.exitcode}"
