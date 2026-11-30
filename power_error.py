import numpy as n
import scipy.constants as sc


nes=[1e9,5e9,1e10,5e10,1e11,5e11,1e12]
lam=sc.c/440.2e6
k=4*n.pi/lam
ti=1000
te=2000
for ne in nes:
    lamd=n.sqrt(sc.epsilon_0*sc.k*te/ne/(sc.e**2))
    alpha2=(k**2)*(lamd**2)
    pwrr=1/((1+alpha2)*(1+alpha2+te/ti))
    pwra=1/(1+te/ti)
    print("ne %g err %1.2f %%"%(ne,(pwra-pwrr)/pwrr*100))


# Faraday rotation for round-trip propagation
# approximate F-region electron density 
# https://en.wikipedia.org/wiki/Faraday_effect
# \lambda^2 R_M
B=52000e-9
TEC=10e16 # 10 TECu
print("Faraday rotation %1.2f (deg)"%((lam**2)*180*2*2.62e-13*B*TEC/n.pi))