import subprocess,sys,concurrent.futures
jobs=[f'{arm}-{s}' for s in range(20) for arm in ('stop','observedcut')]
def task(j):subprocess.run([sys.executable,'world.py',j],check=True)
with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(task,jobs))
