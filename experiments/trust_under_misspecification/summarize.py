import csv
from pathlib import Path
p=Path(__file__).parent
def read(n):return list(csv.DictReader((p/n).open()))
base=read('results.csv');front=read('risk_frontier.csv');stress=read('stress_results.csv');rob=read('robust_results.csv')
print('PILOT 1 — 216,000 strategy-episodes; 18 scenarios; 40 rounds each')
print('Misleading partner, hidden harm prior=.15; honest cue accuracy=.85')
print(f"{'Strategy':32s} {'Proceed':>9s} {'Harm':>9s} {'Audit':>9s}")
for r in base:
 if r['rho']=='0.15' and r['accuracy']=='0.85' and r['actual_attack_warning_prob']=='0.85' and r['subgroup']=='misleading':
  print(f"{r['strategy']:32s} {float(r['cooperation']):9.3f} {float(r['harm']):9.3f} {float(r['inspect']):9.3f}")
print('\nRISK CAP SWEEP — 252,000 strategy-episodes; 18 scenarios')
print(f"{'Cap':>6s} {'Proceed':>9s} {'Harm':>9s} {'Audit':>9s}")
for r in front:
 if r['rho']=='0.15' and r['accuracy']=='0.85' and r['actual_attack_warning_prob']=='0.85' and r['subgroup']=='misleading':
  print(f"{float(r['cap']):6.2f} {float(r['cooperation']):9.3f} {float(r['harm']):9.3f} {float(r['inspect']):9.3f}")
print('\nMISSPECIFICATION — three candidate types vs two; held-out seed')
print('False reassurance; cap .10; actual/model prior .15; K=8')
print(f"{'Model':16s} {'Reserve':>8s} {'Proceed':>9s} {'Harm':>9s} {'Audit':>9s}")
for r in rob:
 if r['mode']=='false_reassurance' and r['cap']=='0.1' and r['actual_rho']=='0.15':
  print(f"{r['model']:16s} {int(r['reserve']):8d} {float(r['cooperation']):9.3f} {float(r['harm']):9.3f} {float(r['inspect']):9.3f}")
print('\nPymdp checks:')
print((p/'parity.log').read_text().strip())
