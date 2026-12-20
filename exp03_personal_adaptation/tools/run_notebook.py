import sys, nbformat, time
from nbclient import NotebookClient
p = sys.argv[1]
nb = nbformat.read(p, as_version=4)
t = time.time()
NotebookClient(nb, timeout=None, kernel_name='adaptive-b9', resources={'metadata': {'path': '.'}}).execute()
nbformat.write(nb, p)
print('done', round(time.time()-t), 's')
for c in nb.cells:
    if c.cell_type == 'code':
        for o in c.get('outputs', []):
            if o.get('name') == 'stdout': print(o['text'][-6000:])
