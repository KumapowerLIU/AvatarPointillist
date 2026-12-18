"""Diagnostic for the optional exact single-query implementation."""
import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avatarpointillist.argeometry.Transformer.single_query import SingleQuery


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library', nargs='+')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    assert torch.cuda.device_count() == 1
    torch.manual_seed(0)
    device = torch.device('cuda',0)
    all_results = {}
    for library in args.library:
        op = SingleQuery(device, library)
        report = []
        all_results[Path(library).name] = report
        for n in (64,128,9600):
            q = torch.randn((1,16,1,64),device=device)
            k,v = (torch.randn((1,16,n,64),device=device) for _ in range(2))
            zero = torch.zeros_like(q)
            indicator = torch.zeros_like(v)
            indicator[:,:,0] = 1
            for name, query, value in [('uniform',zero,v),('denom',q,indicator),('random',q,v),('large',q*5,v)]:
                ref = F.scaled_dot_product_attention(query,k,value)
                got = op(query,k,value)
                bad = (ref.view(torch.int32)!=got.view(torch.int32))
                sample = dict(n=n,test=name,mismatches=bad.sum().item(),max_abs=(ref-got).abs().max().item())
                if sample['mismatches']:
                    ix = tuple(bad.nonzero()[0].tolist())
                    sample['example'] = [float(t[ix]) for t in (ref,got)]
                report.append(sample)
                print(Path(library).name,sample,flush=True)
    args.out.write_text(json.dumps(all_results,indent=2)+'\n')
    return int(any(r['mismatches'] for results in all_results.values() for r in results))


if __name__=='__main__':
    sys.exit(main())
