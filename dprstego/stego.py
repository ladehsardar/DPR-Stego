"""The DPR-Stego hiding scheme: message -> code -> encryption -> noise, and back.

SENDER
  1. error-correcting code: message bits -> codeword bits (repetition, or repetition + LDPC)
  2. encryption: codeword XOR ChaCha20 keystream -> transmitted bits
  3. keyed interleaver: transmitted bits are spread over the 16,384 noise positions
  4. distribution-preserving mapping: each bit chooses the sign of one noise value, and
     its size is drawn at random, so the noise is exactly standard Gaussian.

RECEIVER
  recovered noise -> read the values at the interleaved positions -> decrypt by flipping
  the sign where the keystream bit is 1 -> decode -> message bits.

The code is applied BEFORE encryption, so every bit written into the noise is
pseudo-random. If encryption came first, the parity checks of the code would be
visible to a warden who knows the code.

Decoders are blind: they need no knowledge of the channel (PNG or JPEG quality).
  hard: each value gives only its sign (the plain 0/1 reading)
  soft: each value gives its sign and its size (the confidence reading); the LDPC decoder
        uses normalized min-sum, which does not depend on the scale of its inputs.

Run  python -m dprstego.stego  for a quick self-test (a few seconds, CPU only).
"""
import hashlib
from fractions import Fraction

import numpy as np
from scipy import special, stats

# ----------------------------------------------------------------------------
# Keys, keystreams and the interleaver
# ----------------------------------------------------------------------------
DOMAIN_ENCRYPT, DOMAIN_MAPPING, DOMAIN_INTERLEAVER = 1, 2, 3


def make_key(label):
    """A 32-byte key from a text label (experiments use a fixed label so runs are repeatable)."""
    return hashlib.sha256(label.encode("utf-8")).digest()


def _nonce(domain, index):
    # cryptography's ChaCha20 takes 16 bytes: a 4-byte block counter, then a 12-byte nonce.
    return (0).to_bytes(4, "little") + bytes([domain]) + int(index).to_bytes(11, "little")


def keystream_bytes(key, domain, index, n_bytes):
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms

    encryptor = Cipher(algorithms.ChaCha20(key, _nonce(domain, index)), mode=None).encryptor()
    return np.frombuffer(encryptor.update(bytes(n_bytes)), dtype=np.uint8)


def keystream_bits(key, index, n_bits):
    """Encryption keystream for one image: n_bits values in {0, 1}."""
    return np.unpackbits(keystream_bytes(key, DOMAIN_ENCRYPT, index, (n_bits + 7) // 8))[:n_bits]


def keystream_uniform(key, index, n):
    """n secret uniform numbers in (0, 1) for the mapping, with 53-bit resolution."""
    words = keystream_bytes(key, DOMAIN_MAPPING, index, 8 * n).view("<u8")
    return ((words >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0 ** 53


def interleaver(key, n):
    """A keyed random order of the n noise positions; slot s is written at position perm[s]."""
    seed = int.from_bytes(keystream_bytes(key, DOMAIN_INTERLEAVER, 0, 8).tobytes(), "little")
    return np.random.default_rng(seed).permutation(n)


# ----------------------------------------------------------------------------
# Distribution-preserving mapping
# ----------------------------------------------------------------------------
def bits_to_noise(bits, u):
    """Bit 0 -> a value below 0, bit 1 -> a value above 0, each drawn from its half of N(0, 1).
    With uniform bits and uniform u, the result is exactly standard Gaussian."""
    return special.ndtri((bits.astype(np.float64) + u) / 2.0)


def noise_to_bits(z):
    return (z > 0).astype(np.uint8)


# ----------------------------------------------------------------------------
# LDPC code (systematic, linear-time encoding; rate 1/2 by default)
# ----------------------------------------------------------------------------
class LDPC:
    """Irregular repeat-accumulate LDPC code.

    k message bits and m parity bits (m = k by default: rate 1/2). Each message bit takes part
    in 3 parity checks; the parity bits form a chain (dual-diagonal structure), so encoding is
    a running XOR. Check i: (message bits of check i) XOR p_i XOR p_(i-1) = 0.
    With m != k (other rates) the 3k message edges are spread as evenly as possible over the
    m checks. The rate-1/2 construction is unchanged, so earlier results stay reproducible.
    """

    def __init__(self, k, seed=0, m=None):
        m = k if m is None else int(m)
        self.k, self.m, self.n = k, m, k + m
        rng = np.random.default_rng(seed)
        if m == k:
            layers = [rng.permutation(k)]
            while len(layers) < 3:  # each message bit must use 3 different checks
                p = rng.permutation(k)
                for _ in range(1000):
                    clash = np.flatnonzero(np.any([p == q for q in layers], axis=0))
                    if clash.size == 0:
                        break
                    swap = rng.integers(0, k, clash.size)
                    p[clash], p[swap] = p[swap], p[clash]
                else:
                    raise RuntimeError("could not build the LDPC code")
                layers.append(p)
        else:
            if m < 3:
                raise ValueError("an LDPC code needs at least 3 parity bits")
            # 3k edge ends, each check used floor or ceil(3k/m) times, in random order
            assign = (np.arange(3 * k) % m)[rng.permutation(3 * k)].reshape(3, k)
            for _ in range(1000):  # swaps within a layer keep every check's degree
                clash = (assign[0] == assign[1]) | (assign[0] == assign[2]) | (assign[1] == assign[2])
                bad = np.flatnonzero(clash)
                if bad.size == 0:
                    break
                for i in bad:  # one at a time, so every swap is a true exchange
                    j = 1 if assign[0, i] == assign[1, i] else 2
                    o = int(rng.integers(0, k))
                    assign[j, i], assign[j, o] = assign[j, o], assign[j, i]
            else:
                raise RuntimeError("could not build the LDPC code")
            layers = [assign[0].copy(), assign[1].copy(), assign[2].copy()]
        self.layers = layers
        chk = np.concatenate(layers + [np.arange(m), np.arange(1, m)])
        var = np.concatenate([np.arange(k)] * 3 + [k + np.arange(m), k + np.arange(m - 1)])
        order = np.argsort(chk, kind="stable")
        self.chk, self.var = chk[order], var[order]
        self.starts = np.flatnonzero(np.r_[True, self.chk[1:] != self.chk[:-1]])
        if self.starts.size != m:
            raise RuntimeError("an LDPC check has no connections")

    def encode(self, msg):
        if self.m == self.k:
            s = np.zeros(self.m, dtype=np.uint8)
            for layer in self.layers:
                s[layer] ^= msg
        else:  # several message bits can share a check within one layer
            s = (np.bincount(np.concatenate(self.layers), weights=np.tile(msg, 3).astype(np.float64),
                             minlength=self.m).astype(np.int64) % 2).astype(np.uint8)
        parity = np.bitwise_xor.accumulate(s)
        return np.concatenate([msg.astype(np.uint8), parity])

    def syndrome_ok(self, word):
        return not np.any(np.add.reduceat(word[self.var], self.starts) % 2)

    def decode(self, llr, max_iter=100, alpha=0.8):
        """Normalized min-sum. llr > 0 means bit 0 (standard convention); 0 means unknown.
        Returns (message bits, converged)."""
        chk, var, starts = self.chk, self.var, self.starts
        c2v = np.zeros(chk.size)
        word = (llr < 0).astype(np.uint8)
        for _ in range(max_iter):
            total = llr + np.bincount(var, weights=c2v, minlength=self.n)
            word = (total < 0).astype(np.uint8)
            if self.syndrome_ok(word):
                return word[: self.k], True
            v2c = total[var] - c2v
            mag, neg = np.abs(v2c), v2c < 0
            min1 = np.minimum.reduceat(mag, starts)
            at_min = np.flatnonzero(mag == min1[chk])
            _, first = np.unique(chk[at_min], return_index=True)
            argmin = at_min[first]
            mag2 = mag.copy()
            mag2[argmin] = np.inf
            min2 = np.minimum.reduceat(mag2, starts)
            out = min1[chk]
            out[argmin] = min2[chk[argmin]]
            parity = np.add.reduceat(neg.astype(np.int64), starts) % 2
            sign = np.where((parity[chk] ^ neg) == 1, -1.0, 1.0)
            c2v = alpha * out * sign
        return word[: self.k], False


# ----------------------------------------------------------------------------
# Codes on the whole noise: repetition alone, or repetition + LDPC
# ----------------------------------------------------------------------------
class Code:
    """A code on n_slots noise positions.

    r       repetition factor: each coded bit is written into r noise positions
    ldpc    True: the coded bits come from an LDPC code (repetition + LDPC)
            False: the message bits are repeated directly (repetition only)
    ldpc_k  message bits of the LDPC code; default: half of the coded bits (rate 1/2).
            Example: r = 1, ldpc_k = 3 * n_slots // 4 gives a rate-3/4 LDPC code.
    If r does not divide n_slots, the last few slots stay unused (they carry random bits).
    """

    def __init__(self, n_slots, r, ldpc, ldpc_seed=0, ldpc_k=None):
        self.r, self.use_ldpc, self.n_slots = r, ldpc, n_slots
        self.n_coded = n_slots // r
        self.n_used = self.n_coded * r
        if ldpc:
            self.k = self.n_coded // 2 if ldpc_k is None else int(ldpc_k)
            if not 0 < self.k < self.n_coded - 2:
                raise ValueError("ldpc_k does not fit the coded bits")
            self.ldpc = LDPC(self.k, seed=ldpc_seed + self.k, m=self.n_coded - self.k)
        else:
            self.k, self.ldpc = self.n_coded, None
        if not ldpc:
            self.name = f"rep{r}"
        elif ldpc_k is None:
            self.name = f"rep{r}+LDPC"
        else:
            rate = Fraction(self.k, self.n_coded).limit_denominator(64)
            self.name = f"LDPC {rate}" if r == 1 else f"rep{r}+LDPC {rate}"

    def encode(self, msg):
        coded = self.ldpc.encode(msg) if self.use_ldpc else msg.astype(np.uint8)
        out = np.repeat(coded, self.r)  # slot j*r .. j*r+r-1 hold coded bit j
        if self.n_used < self.n_slots:
            out = np.concatenate([out, np.zeros(self.n_slots - self.n_used, dtype=np.uint8)])
        return out

    def _combine(self, evidence):
        """Sum the r copies of each coded bit. evidence > 0 means bit 1."""
        return evidence[: self.n_used].reshape(self.n_coded, self.r).sum(axis=1)

    def decode(self, values, key_bits, soft, max_iter=100, alpha=0.8):
        """values: recovered noise values at the code's slots, in slot order.
        key_bits: keystream bits of those slots. Returns (message bits, converged)."""
        flip = 1.0 - 2.0 * key_bits  # decryption: flip the sign where the keystream bit is 1
        if soft:
            evidence = values * flip
        else:
            evidence = np.where(values > 0, 1.0, -1.0) * flip  # majority vote for hard reading
        combined = self._combine(evidence)
        if not self.use_ldpc:
            return (combined > 0).astype(np.uint8), True
        llr = -combined  # LDPC convention: positive means bit 0; a tie (0) means unknown
        if not soft:
            llr = np.sign(llr)
        return self.ldpc.decode(llr, max_iter=max_iter, alpha=alpha)


def build_codes(n_slots, specs, ldpc_seed=0, min_bits=8):
    """specs: list of (r, use_ldpc). Codes that would carry fewer than min_bits are skipped."""
    codes = []
    for r, use_ldpc in specs:
        if n_slots % (r * (2 if use_ldpc else 1)) == 0 and n_slots // (r * (2 if use_ldpc else 1)) >= min_bits:
            codes.append(Code(n_slots, r, use_ldpc, ldpc_seed))
    return codes


# ----------------------------------------------------------------------------
# Sender and receiver for one image
# ----------------------------------------------------------------------------
def embed(msg, code, key, index, perm):
    """Message -> starting noise (flat array of len(perm) values) and the transmitted bits."""
    n = perm.size
    coded = code.encode(msg)
    ks = keystream_bits(key, index, n)
    slot_bits = coded ^ ks
    bits = np.empty(n, dtype=np.uint8)
    bits[perm] = slot_bits
    z = bits_to_noise(bits, keystream_uniform(key, index, n))
    return z, bits


def virtual_key_bits(bits, code, msg, perm):
    """Evaluate another code on the same image. The transmitted bits are uniform and independent
    of any codeword, so bits XOR codeword is a valid keystream: decoding with it is exactly what a
    receiver of that code would face."""
    return bits[perm] ^ code.encode(msg)


def extract(z_hat, code, key_bits, perm, soft, **kw):
    return code.decode(z_hat[perm], key_bits, soft, **kw)


# ----------------------------------------------------------------------------
# Self-test
# ----------------------------------------------------------------------------
def self_test(verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    rng = np.random.default_rng(0)
    key = make_key("self-test")

    # 1. ChaCha20 against the RFC 7539 test vector (all-zero key and nonce)
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
    block = Cipher(algorithms.ChaCha20(bytes(32), bytes(16)), mode=None).encryptor().update(bytes(16))
    assert block.hex() == "76b8e0ada0f13d90405d6ae55386bd28", "ChaCha20 does not match its test vector"
    say("  OK  ChaCha20 matches its official test vector")

    # 2. the mapping: signs carry the bits, values are exactly N(0, 1)
    n = 400_000
    bits = keystream_bits(key, 7, n)
    z = bits_to_noise(bits, keystream_uniform(key, 7, n))
    assert np.array_equal(noise_to_bits(z), bits)
    ks = stats.kstest(z, "norm")
    say(f"  OK  mapping: signs = bits; mean {z.mean():+.4f}, std {z.std():.4f}, "
        f"KS test against N(0,1) p = {ks.pvalue:.2f}")
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1) < 0.01 and ks.pvalue > 1e-4

    # 3. LDPC: valid codewords, and decoding a noisy channel
    code = LDPC(1024, seed=1)
    msg = rng.integers(0, 2, 1024).astype(np.uint8)
    cw = code.encode(msg)
    assert code.syndrome_ok(cw)
    noisy = cw ^ (rng.random(cw.size) < 0.04)
    out, conv = code.decode(np.where(noisy == 1, -1.0, 1.0))
    assert conv and np.array_equal(out, msg)
    say("  OK  LDPC: codewords satisfy all checks; 4% flipped bits are corrected")

    # 4. every code round-trips through embed/extract without noise, and with noise
    perm = interleaver(key, 4096)
    for c in build_codes(4096, [(64, False), (16, False), (16, True), (4, True), (2, True)]):
        m = rng.integers(0, 2, c.k).astype(np.uint8)
        z, b = embed(m, c, key, 3, perm)
        kb = virtual_key_bits(b, c, m, perm)
        assert np.array_equal(kb, keystream_bits(key, 3, 4096)), "keystream reconstruction failed"
        for soft in (False, True):
            out, _ = extract(z, c, kb, perm, soft)
            assert np.array_equal(out, m), f"{c.name} failed without noise"
        noisy = 0.9 * z + 0.25 * rng.standard_normal(z.size)
        out, _ = extract(noisy, c, kb, perm, soft=True)
        assert np.array_equal(out, m), f"{c.name} failed with mild noise"
    say("  OK  all codes recover the message, with and without noise")

    # 5. other LDPC rates and codes that leave a few slots unused
    for c, noise in ((Code(4096, 1, True, ldpc_k=3072), 0.05), (Code(4096, 1, True, ldpc_k=1365), 0.4),
                     (Code(4096, 3, True), 0.3), (Code(4096, 5, False), 0.3)):
        if c.use_ldpc:
            assert c.ldpc.syndrome_ok(c.ldpc.encode(rng.integers(0, 2, c.k).astype(np.uint8)))
        m = rng.integers(0, 2, c.k).astype(np.uint8)
        z, b = embed(m, c, key, 5, perm)
        kb = virtual_key_bits(b, c, m, perm)
        assert np.array_equal(kb, keystream_bits(key, 5, 4096)), "keystream reconstruction failed"
        for soft in (False, True):
            assert np.array_equal(extract(z, c, kb, perm, soft)[0], m), f"{c.name} failed without noise"
        noisy = z + noise * rng.standard_normal(z.size)
        assert np.array_equal(extract(noisy, c, kb, perm, soft=True)[0], m), f"{c.name} failed with mild noise"
    say("  OK  LDPC rates 1/3 and 3/4, and codes with unused slots, recover the message")
    say("Scheme self-test passed.")
    return True


if __name__ == "__main__":
    print("DPR-Stego scheme self-test")
    self_test()
