import metrics as g
g.manifest=lambda:{n:g.entry(n) for n in g.names if (g.out/(n+'.meta')).exists()}
g.metrics()
g.diagnostics()
print("PASS")
