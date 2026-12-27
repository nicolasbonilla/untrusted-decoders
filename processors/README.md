# Processors and simulations: from the runs to the numbers

**Start here.** [`doubts.jsonl.gz`](doubts.jsonl.gz) (1.3 MB) holds, for each of 2148 public experiments with 78 million runs, the histogram of the doubt of the check and, for every decoder with
published answers, in which bins it errs. Everything that the paper says about the law on processors and about decoders behind the check follows from it:

```bash
python processors/law_from_doubts.py                  # y against the square root of x, the half circle, the price: record by record
python processors/law_from_doubts.py --decoders       # every published decoder alone and behind the check
python processors/law_from_doubts.py --plain          # another check (weights of the noise model alone), the same law
python processors/law_from_doubts.py --compare        # 5896 counts against the results of the programs below
```

The other programs read the full outputs of the runs (`runs/output`, not copied here because of their size) and write the JSON files of this folder. Each of them says at the top how it is called;
[`docs/REPRODUCE.md`](../docs/REPRODUCE.md) lists the commands.
