#!/usr/bin/env python3
"""Sends many requests at once and reports speed and waiting times.

Start the server first, then: ./scripts/load_test.py --users 1 4 8 16
"""
import argparse
import asyncio
import json
import statistics
import time

PROMPTS = ["Once upon a time", "Lily and Ben went to the park", "The little dog saw a big red ball",
           "Tom had a small blue boat", "One day, a bird found a shiny key", "Mia wanted to bake a cake"]


async def one_request(host, port, prompt, tokens, seed):
    """Returns (tokens received, seconds to the first one, seconds in total)."""
    body = json.dumps({"prompt": prompt, "max_tokens": tokens, "seed": seed}).encode()[:-1]
    body += b', "stream": true}'
    start = time.perf_counter()
    reader, writer = await asyncio.open_connection(host, port)
    writer.write(b"POST /v1/completions HTTP/1.1\r\nHost: %s\r\nContent-Length: %d\r\n\r\n"
                 % (host.encode(), len(body)) + body)
    await writer.drain()
    status = await reader.readline()
    if b" 200 " not in status:
        raise RuntimeError(status.decode().strip() or "no answer")
    count, first, finished = 0, None, False
    while line := await reader.readline():
        if line.startswith(b"data: [DONE]"):
            finished = True
        elif line.startswith(b"data: "):
            if first is None:
                first = time.perf_counter() - start
            count += 1
    writer.close()
    if not finished:
        raise RuntimeError("the answer was cut off")
    return count - 1, first, time.perf_counter() - start  # the last event has no token


async def level(args, users):
    async def user(u):
        results = []
        for r in range(args.requests):
            prompt = PROMPTS[(u + r) % len(PROMPTS)]
            results.append(await one_request(args.host, args.port, prompt, args.tokens, u * 1000 + r))
        return results

    start = time.perf_counter()
    done = [x for user_results in await asyncio.gather(*map(user, range(users))) for x in user_results]
    seconds = time.perf_counter() - start
    firsts = sorted(x[1] * 1000 for x in done)
    per_user = statistics.median(x[0] / x[2] for x in done)
    p95 = firsts[min(len(firsts) - 1, int(len(firsts) * 0.95))]
    print(f"| {users} | {sum(x[0] for x in done) / seconds:.0f} | {per_user:.0f} "
          f"| {statistics.median(firsts):.0f} ms | {p95:.0f} ms |", flush=True)


async def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--users", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--requests", type=int, default=5, help="requests per user")
    p.add_argument("--tokens", type=int, default=200)
    args = p.parse_args()
    await one_request(args.host, args.port, "Once", 32, 0)  # warm up
    print("| Users | Total tokens/sec | Per user | First token, median | First token, p95 |")
    print("|---:|---:|---:|---:|---:|")
    for users in args.users:
        await level(args, users)


asyncio.run(main())
