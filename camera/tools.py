import numpy as np

def order(k):
    ordered = np.argsort(k)
    ko = k[ordered]
    return ordered, ko

def pos_half(arr, order):
    N = len(order)
    return arr[order][N//2:]



def abs_diff(arr, comp):
    return np.abs(arr - comp)

def rel_diff(arr,comp):
    return np.abs(abs_diff(arr,comp)/comp)

# Vidre: 
# lage funksjon som tar inn ell og nu og teoretiske verdier, og k, og gir ut alt over

def diff(k,ell, n, lt , nt):
    """Returns:kp,[ellp, ell_abs, ell_rel], [np,n_abs, n_rel]"""
    o, ko = order(k)
    kp = pos_half(ko,o)
    ellp = pos_half(ell,o)
    np = pos_half(n,o)

    ltp = lt(kp)
    ntp = nt(kp)

    ell_abs = abs_diff(ellp,ltp)
    ell_rel = rel_diff(ellp,ltp)

    n_abs = abs_diff(np,ntp)
    n_rel = rel_diff(np,ntp)

    return kp,[ellp, ell_abs, ell_rel], [np,n_abs, n_rel]
