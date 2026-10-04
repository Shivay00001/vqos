"""Cryptanalysis Lab tests — toy-scale educational demos, all local.

Safety: nothing here touches real hashes, passwords, or key sizes.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quantumos import cryptanalysis as C

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")


def test_shor_15():
    d = C.shor_demo(15, shots=1024, seed=7)
    check("shor/15", d["factors"] == [3, 5], f"factors={d['factors']}")


def test_shor_21():
    d = C.shor_demo(21, shots=2048, seed=7)
    check("shor/21", 3 in d["factors"] and 7 in d["factors"],
          f"factors={d['factors']}")


def test_shor_33():
    d = C.shor_demo(33, shots=2048, seed=7)
    check("shor/33", 3 in d["factors"] and 11 in d["factors"],
          f"factors={d['factors']} (a={d['a']})")


def test_grover_pin():
    d = C.grover_pin_demo(1234, shots=256, seed=7)
    check("grover/pin", d["success"] and d["found"] == 1234,
          f"found={d['found']} share={d['dominant_share']:.2f} "
          f"iters={d['grover_iterations']}")


def test_grover_hash_preimage():
    d = C.grover_hash_preimage_demo(preimage=173, shots=256, seed=7)
    check("grover/hash-preimage", d["success"] and d["found"] == 173,
          f"digest={d['target_digest']} found={d['found']}")


def test_hash_table():
    rows = dict((n, (c, q)) for n, c, q, _note in C.hash_security_table())
    check("hash-table/sha256-128", rows["SHA-256"][1] == 128,
          f"quantum bits={rows['SHA-256'][1]}")
    check("hash-table/rsa-broken", rows["RSA-2048"][1] == 0)
    check("hash-table/kyber-safe", rows["ML-KEM-1024 (Kyber)"][1] == 256)
    check("hash-table/aes128-64", rows["AES-128"][1] == 64)


def test_honest_notes_present():
    d = C.shor_demo(15, shots=256, seed=7)
    check("notes/shor-reality", "RSA-2048" in d["reality_note"])
    check("notes/post-quantum", "Kyber" in d["post_quantum"])
    p = C.grover_pin_demo(42, shots=64, seed=7)
    check("notes/grover-reality", "bcrypt" in p["reality_note"] or "SHA-256" in p["reality_note"])


if __name__ == "__main__":
    for name in sorted(k for k, v in globals().items()
                       if k.startswith("test_") and callable(v)):
        globals()[name]()
    print(f"\n{len(PASS)} passed, {len(FAIL)} failed")
    sys.exit(1 if FAIL else 0)
