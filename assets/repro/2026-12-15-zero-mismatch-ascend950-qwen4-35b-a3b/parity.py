"""CPU examples for the Qwen4 article. No third-party packages required.

No arguments: exercise both checks with synthetic inputs. Three paths:
read ordered JSON Lines from rollout, old policy and actor, respectively.
These are independent exports, not the trainer's native .pt files.
Each line is a complete position, including any masked position:
{"step":1,"policy":"v0","response":0,"position":0,"token":3,"valid":true,"prefix_sha256":"<64 lowercase hex digits>","bits":"bf000000"}
Hash the unpadded prefix token IDs encoded as big-endian uint32 values.
For valid positions, bits is exactly the 8 hex digits of an FP32 value,
e.g. struct.pack(">f", score).hex() for a finite FP32 score. Masked
positions may omit bits. Compare complete exports in ascending key order.
The caller must verify expected coverage against a separate run manifest.
"""
import argparse
import hashlib
import json
import math
import re
import struct
from contextlib import ExitStack
from itertools import zip_longest


def as_float(bits):
    return struct.unpack(">f", bytes.fromhex(bits))[0]


def bf16(value):
    """Round an FP32 number to bfloat16, ties to even, for the finite example."""
    word, = struct.unpack(">I", struct.pack(">f", value))
    word = (word + 0x7fff + ((word >> 16) & 1)) & 0xffff0000
    return struct.unpack(">f", struct.pack(">I", word))[0]


def parse(row, where):
    if not isinstance(row, dict):
        raise ValueError(where + ": expected an object")
    for k in ("step", "response", "position", "token"):
        if type(row.get(k)) is not int or row[k] < 0:
            raise ValueError(where + ": invalid " + k)
    if not isinstance(row.get("policy"), str) or not row["policy"].strip():
        raise ValueError(where + ": missing policy version")
    prefix = row.get("prefix_sha256")
    if not isinstance(prefix, str) or not re.fullmatch("[0-9a-f]{64}", prefix):
        raise ValueError(where + ": invalid prefix digest")
    if type(row.get("valid")) is not bool:
        raise ValueError(where + ": invalid mask")
    bits = row.get("bits")
    if row["valid"]:
        if not isinstance(bits, str) or not re.fullmatch("[0-9a-fA-F]{8}", bits):
            raise ValueError(where + ": invalid FP32 encoding")
        if not math.isfinite(as_float(bits)):
            raise ValueError(where + ": nonfinite score")
        bits = bits.lower()
    key = row["step"], row["response"], row["position"]
    return key, (row["policy"], row["token"], prefix, row["valid"]), bits


def compare(rollout, old, actor):
    previous = None
    policy = None
    count = 0
    bad = [0, 0]
    first = [None, None]
    for i, rows in enumerate(zip_longest(rollout, old, actor), 1):
        if any(row is None for row in rows):
            raise ValueError(f"line {i}: missing record or unequal lengths")
        parsed = [parse(row, f"{engine} line {i}")
                  for engine, row in zip(("rollout", "old", "actor"), rows)]
        key, identity, _ = parsed[0]
        if any(p[:2] != (key, identity) for p in parsed[1:]):
            raise ValueError(f"line {i}: different key, policy, token, prefix or mask")
        if previous is not None:
            if key <= previous:
                raise ValueError(f"line {i}: unordered or duplicate key")
            if key[0] == previous[0] and identity[0] != policy:
                raise ValueError(f"line {i}: multiple policy versions in one step")
        previous, policy = key, identity[0]
        if not identity[-1]:
            continue
        count += 1
        for j in range(2):
            left, right = parsed[j][2], parsed[j + 1][2]
            if left != right:
                bad[j] += 1
                if first[j] is None:
                    first[j] = (key, left, right)
    if not count:
        raise ValueError("no valid positions")
    print(f"valid={count} A={bad[0]} B={bad[1]}")
    for name, detail in zip("AB", first):
        if detail:
            print(f"  first {name}: (step, response, position)={detail[0]} "
                  f"{detail[1]} vs {detail[2]}")
    return tuple(bad)


def demo():
    for length in (1024, 1025):
        prefix = max(0, (length - 1) // 32 * 32)
        print(f"prompt {length}: {prefix} chunked + {length - prefix} recurrent")
    a, b, c, d = 256, -256, 1, 1
    acbd = bf16(bf16(a + c) + bf16(b + d))
    abcd = bf16(bf16(a + b) + bf16(c + d))
    print(f"BF16 sums: (a+c)+(b+d)={acbd:g}  (a+b)+(c+d)={abcd:g}")
    if (acbd, abcd) != (1, 2):
        raise RuntimeError("unexpected BF16 results")
    row = dict(step=1, response=0, position=0, token=3, policy="v0", valid=True,
               prefix_sha256=hashlib.sha256(struct.pack(">I", 42)).hexdigest(),
               bits="bf000000")
    pad = dict(row, position=1, valid=False, bits=None)
    clean = [row, pad]
    changed = [dict(row, bits="bf000001"), pad]
    delta = abs(as_float("bf000000") - as_float("bf000001"))
    print(f"One-bit change: absolute difference {delta:.9g}, printed as {delta:.6f}")
    for label, streams, expected in (
        ("Same inputs", (clean, clean, clean), (0, 0)),
        ("Flip rollout bit", (changed, clean, clean), (1, 0)),
        ("Flip actor bit", (clean, clean, changed), (0, 1)),
    ):
        print(label, end="  ")
        if compare(*streams) != expected:
            raise RuntimeError("unexpected mismatch counts")
    print("Synthetic checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", metavar="JSONL")
    args = parser.parse_args()
    if not args.paths:
        demo()
        return 0
    if len(args.paths) != 3:
        parser.error("provide rollout, old-policy and actor files in that order")
    try:
        with ExitStack() as stack:
            files = [stack.enter_context(open(p, encoding="utf-8")) for p in args.paths]
            return int(any(compare(*(map(json.loads, f) for f in files))))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
