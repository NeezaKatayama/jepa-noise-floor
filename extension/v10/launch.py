import subprocess,sys,concurrent.futures
def task(j):subprocess.run([sys.executable,'experiment.py',*j],check=True)
jobs=[(arm,str(i)) for arm in ('dense9','dense10','oneBlind','rollBlind','supervised','one','roll') for i in range(20)]
with concurrent.futures.ThreadPoolExecutor(6) as pool:list(pool.map(task,jobs))
