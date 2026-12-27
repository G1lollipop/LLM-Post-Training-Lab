"""Render aggregate-only SVG learning curves with the standard library."""
import json
from pathlib import Path
import sys


def render(data):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="820" viewBox="0 0 1040 820">',
             '<rect width="100%" height="100%" fill="#f7fafc"/>',
             '<g font-family="Segoe UI, sans-serif" fill="#18304a">']
    def label(x,y,text,size=14,color="#18304a",weight=400):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}">{text}</text>')
    def graph(x,y,title,series,upper,steps,lower=0):
        label(x,y,title,17,weight=600)
        for i in range(5):
            py=y+30+40*i
            val=upper-(upper-lower)*i/4
            label(x-46,py+4,f"{val:.3g}",12)
            parts.append(f'<path d="M{x} {py}h400" stroke="#d6e1eb"/>')
        for i in range(5):
            label(x+100*i-4,y+212,str(steps*i//4),12)
        for color,values in series:
            points=[]
            for step,v in values:
                px=x+400*step/steps
                py=y+30+160*(upper-v)/(upper-lower)
                points.append(f"{px:.2f},{py:.2f}")
                if len(values)<=16:
                    parts.append(f'<circle cx="{px}" cy="{py}" r="3" fill="{color}"/>')
            parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')

    label(68,39,"GSM8K  /  Online GRPO",25,weight=700)
    label(68,66,"Horizontal axis shows updates. Training points use fresh questions. Greedy scores use the same 192 questions.")
    colors=["#1263a4","#ab4900","#00806b","#793da4","#687786"]
    curves=[data["training"][k]["curve"] for k in ("control","kl01","kl04","kl001")]
    curves.append(data["repeat"]["training"]["control"]["curve"])
    for i,name in enumerate(["0 (E8)","0.01","0.04","0.001","0 repeat"]):
        label(68+188*i,99,"Beta "+name,15,colors[i],600)
    def lines(key,n=1,scale=1):
        return [(colors[i],[(s["step"],s[key]*scale) for s in c[:64 if n==1 else 16]])
                for i,c in enumerate(curves[:n])]
    scores=data["development"]["192"]["metrics"]
    dev=[(i,scores[f"control-{i}" if i else "sft"]["strict_correct"]) for i in [0,8,16,32,64]]
    graph(68,136,"E8   Greedy correct / 192",[(colors[0],dev)],100,64,76)
    graph(578,136,"E8   Sampled reward / completion",lines("reward"),.8,64)
    graph(68,370,"E8   Entropy, nats / token",lines("entropy"),.6,64,.2)
    graph(578,370,"E8   Mixed groups / 16",lines("mixed"),16,64)
    graph(68,605,"E8   Forward KL, millinats / token",lines("kl",1,1000),16,64)
    graph(578,605,"E9   Forward KL, millinats / token",lines("kl",5,1000),2.4,16)
    return "\n".join(parts+["</g></svg>"])


if __name__=="__main__":
    Path(sys.argv[2]).write_text(render(json.loads(Path(sys.argv[1]).read_bytes())),encoding="utf8")
