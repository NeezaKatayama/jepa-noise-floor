"""Recompute the contact tests from archived weights and locally generated evaluation inputs."""
from control import fitheads
from planning import *
folder=Path(sys.argv[1])
fit,test,bank=[load(folder,k) for k in ['fit','test','contact']]
x,d,a,hits=bank
assert torch.equal(hits,torch.tensor(json.loads(Path('runs/contact-outcomes.json').read_text())))
for mode in ['one','observed','roll']:
    for s in range(5):
        net=restore(Path('weights'),mode,s)
        r=json.loads(Path(f'runs/{mode}-{s}.json').read_text())
        for h in [4,8]:
            actual=contact_score(net,fit,test,h)
            assert actual==r[str(h)],(mode,s,h)
        head,_,_=fitheads(net,fit)
        enc,pred=net
        with torch.no_grad():
            p=enc(x,d)[:,None].expand(-1,16,-1)
            for t in range(8):p=transition(pred,p,a[:,:,t//4])
            choice=head(p).argmax(1)
        ref=json.loads(Path(f'runs/ctrl-{mode}-{s}.json').read_text())
        assert choice.tolist()==ref['picks'],(mode,s)
        print(mode,s,'matched',flush=True)
