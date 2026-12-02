"""Exact codeword p-value for top-1 vote histograms.

Null hypothesis H0: the model's predictions on the identity's query images are independent of
the identity's codeword. This holds for any model never trained with that codeword, because the
codeword is drawn uniformly from {0..9}^16 by an HMAC stream of the secret key in its own domain,
and neither the patches nor the backgrounds depend on it.

Statistic: S(w) = sum over positions p of hist[p][w[p]] (number of query images whose top-1 equals
the codeword symbol). Under H0, W is uniform on {0..9}^16 and independent of the histograms, so the
exact distribution of S(W) is the convolution of 16 uniform picks from each position's histogram.
Positions, not images, are the random units: within-position correlation does not inflate it.

p = P(S(W) >= S(observed codeword)).
"""
from fractions import Fraction

SYMBOLS = 10


def exact_pvalue(hist, word, exact=False):
    if len(hist) != len(word) or any(len(h) != SYMBOLS for h in hist):
        raise ValueError('hist must be positions x 10 symbol counts')
    if any(type(w) is not int or not 0 <= w < SYMBOLS for w in word):
        raise ValueError('codeword symbols must be ints in 0..9')
    observed = sum(h[w] for h, w in zip(hist, word))
    one = Fraction(1) if exact else 1.0
    dist = {0: one}
    for h in hist:
        new = {}
        for total, prob in dist.items():
            for c in h:
                new[total + c] = new.get(total + c, 0) + prob / SYMBOLS
        dist = new
    return sum(prob for total, prob in dist.items() if total >= observed), observed


if __name__ == '__main__':
    import itertools
    import random
    # Brute-force check on a small case: 3 positions, enumerate all 1000 codewords.
    rng = random.Random(0)
    for _ in range(20):
        hist = [[rng.randrange(6) for _ in range(SYMBOLS)] for _ in range(3)]
        word = [rng.randrange(SYMBOLS) for _ in range(3)]
        obs = sum(h[w] for h, w in zip(hist, word))
        brute = Fraction(sum(sum(h[w] for h, w in zip(hist, c)) >= obs
                             for c in itertools.product(range(SYMBOLS), repeat=3)), 1000)
        assert exact_pvalue(hist, word, exact=True)[0] == brute
    # Validity: under H0 (codeword independent of histograms) P(p <= a) <= a.
    hist = [[rng.randrange(50) for _ in range(SYMBOLS)] for _ in range(16)]
    ps = [exact_pvalue(hist, [rng.randrange(SYMBOLS) for _ in range(16)])[0] for _ in range(2000)]
    for a in (.01, .05, .2):
        assert sum(p <= a for p in ps) / len(ps) <= a + .015, a
    # A perfectly embedded identity (all 200 votes on the codeword symbol) gives p = 1e-16.
    word = [rng.randrange(SYMBOLS) for _ in range(16)]
    perfect = [[200 if s == w else 0 for s in range(SYMBOLS)] for w in word]
    assert abs(exact_pvalue(perfect, word)[0] - 1e-16) < 1e-20
    print('pvalue self-test ok')
