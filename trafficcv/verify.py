"""Compare deterministic benchmark metrics, never wall-clock timings."""
import argparse,json,math

def metrics(report):
    return [{k:v for k,v in row.items() if not k.endswith("_timing")} for row in report["rows"]]

def equal(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)) and isinstance(b,(int,float)): return math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8)
    return a==b

def main():
    p=argparse.ArgumentParser(); p.add_argument("reference");p.add_argument("candidate");a=p.parse_args()
    left=json.load(open(a.reference)); right=json.load(open(a.candidate))
    if not equal(metrics(left),metrics(right)): raise SystemExit("Benchmark quality metrics differ")
    print(f"Reproduced all {len(left['rows'])} configuration quality metrics (timings excluded)")

if __name__=="__main__": main()
