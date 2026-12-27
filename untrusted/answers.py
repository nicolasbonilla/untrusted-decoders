"""What a decoder hands in: one bit for every run."""
import numpy as np


def bits(answers, runs):
    """the answers of a decoder as an array of 0 and 1, one for each of `runs` runs.

    Probabilities, signs, log-odds, a missing answer or a wrong number of them are refused and not rounded: a test that guesses what a decoder meant tests the guess."""
    if answers is None:
        raise TypeError("the decoder returned None; wanted is an array of %d bits, one for each run" % runs)
    a = np.asarray(answers)
    if a.dtype.kind not in "buif":
        raise TypeError("the answers must be numbers, 0 or 1, one for each run; got %s" % (type(answers).__name__ if a.dtype == object else a.dtype))
    if a.size != runs or (a.ndim > 1 and max(a.shape) != a.size):
        raise ValueError("wanted are %d answers, one bit for each run; got an array of the shape %s" % (runs, a.shape))
    if not np.isin(a, (0, 1)).all():
        raise ValueError("an answer must be 0 or 1.  Turn a probability q of a flipped bit into q > 0.5, and a sign or log-odds into its sign, before it is handed in")
    return a.reshape(-1).astype(np.uint8)
