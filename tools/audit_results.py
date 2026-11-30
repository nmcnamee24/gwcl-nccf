"""Independently recount saved F1/counts; never modifies evidence."""
import csv,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]/'results'
def main():
    counts={}
    for name in ['strategy_endpoints_per_seed.csv','baseline_stage_cells.csv','nccf_aligned_stage_cells.csv']:
        rows=list(csv.DictReader((ROOT/name).open()))
        for r in rows:
            tp,fp,fn,tn,n=[float(r[k]) for k in ['tp','fp','fn','tn','n']]
            if not all(x>=0 and x.is_integer() for x in [tp,fp,fn,tn,n]) or tp+fp+fn+tn!=n:raise ValueError('invalid counts: '+name)
            expected=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
            if not math.isclose(expected,float(r['f1']),abs_tol=1e-12):raise ValueError('F1 differs: '+name)
        counts[name]=len(rows)
    print(json.dumps(dict(status='passed',recounted_rows=counts),indent=2))
if __name__=='__main__':main()
