import torch


def confusion(predicted, target):
    predicted, target = predicted.bool(), target.bool()
    dims = (0, 2, 3)
    return torch.stack(((predicted & target).sum(dims),
                        (predicted & ~target).sum(dims),
                        (~predicted & target).sum(dims)))


def summarize(counts):
    tp, fp, fn = counts.tolist()

    def ratio(numerators, denominators):
        return [n / d if d else None for n, d in zip(numerators, denominators)]

    return {
        "fp": fp, "fn": fn,
        "dice": ratio([2 * x for x in tp], [2*x+y+z for x,y,z in zip(tp,fp,fn)]),
        "iou": ratio(tp, [x+y+z for x,y,z in zip(tp,fp,fn)]),
        "precision": ratio(tp, [x+y for x,y in zip(tp,fp)]),
        "recall": ratio(tp, [x+y for x,y in zip(tp,fn)]),
    }

