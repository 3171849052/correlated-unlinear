import first_attempt as m

m.init(633)
print(m.R, m.sens(m.C0).min(), m.sens(m.C0).max())
for j in [1, 3, 4]:
    c, d = m.solve(j, 1, 20)
    print(j, d)
