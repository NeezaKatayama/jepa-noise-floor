"""Two secondary analyses with exactly paired episodes and fixed heads."""
from analyze19 import np,Path,OUT,A,S,stats,write
def main():
    OUT.mkdir(exist_ok=True)
    rows=[]
    records={}
    for s in range(20):
        for a in (A if s>=10 else ("obs","roll")):
            path=Path("secondary")/f"{a}-{s}.npz"
            with np.load(path) as d:
                for k in d.files:
                    records[a,s,k]=d[k]
                    if k=="current" and s>=10:
                        np.testing.assert_array_equal(d[k],np.load(f"runs/{a}-{s}.npz")["obs"])
    def vals(a,k,group=S):
        return np.array([records[a,s,k] for s in group])*100/9
    p4={int(records[a,s,"positives4"]) for a in A for s in S}
    assert len(p4)==1
    print("Contacts at step 4",p4.pop())
    for a in A:
        rows.append([a,*stats(vals(a,"step8"),vals(a,"step4"))])
    write("fixed","encoder step8 step4 growth lo hi increased",rows)
    rows=[]
    for name,x,y in [("cut","obs_cut","roll_cut"),("full","obs","roll")]:
        for k in ("step4","step8"):
            rows.append([name,k,*stats(vals(x,k),vals(y,k))])
        rows.append([name,"growth",*stats(vals(x,"step8")-vals(x,"step4"),vals(y,"step8")-vals(y,"step4"))])
    write("fixed_contrasts","comparison horizon first second gain lo hi favorable",rows)
    rows=[]
    for group in (range(10),S):
        for k in ("prior","current"):
            rows.append([min(group),max(group),k,*stats(vals("obs",k,group),vals("roll",k,group))])
    write("cohorts","first_seed last_seed starts observed roll gain lo hi favorable",rows)
if __name__=="__main__":main()
