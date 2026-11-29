"""Verify baud-lag ambiguity cancellation for the actual SYISR code set."""
from pathlib import Path
import numpy as np

path = Path(__file__).resolve().parent.parent/'m32-reference.bc'
codes = np.array([[1 if bit == '+' else -1 for bit in line.strip()]
                  for line in path.read_text().splitlines() if line.strip()])
assert codes.shape == (64,32)
for lag in range(1,32):
    products = codes[:,lag:]*codes[:,:-lag]
    gram = products.T @ products
    np.testing.assert_array_equal(gram,64*np.eye(32-lag,dtype=int))
print('PASS all 31 baud-lag code-product Gram matrices: exact range cancellation')
# Check FFT correlation orientation using genuinely complex codes.
rng = np.random.default_rng(81)
code = np.exp(1j*rng.uniform(-np.pi,np.pi,23))
x = rng.normal(size=71)+1j*rng.normal(size=71)
for lag in range(1,len(code)):
    data = x[lag:]*x[:-lag].conj()
    template = code[lag:]*code[:-lag].conj()
    nf = 1 << (len(data)+len(template)-2).bit_length()
    decoded = np.fft.ifft(np.fft.fft(data,nf)*np.fft.fft(template,nf).conj())
    expected = np.array([np.sum(data[r:r+len(template)]*template.conj())
                         for r in range(len(x)-len(code)+1)])
    np.testing.assert_allclose(decoded[:len(expected)],expected,atol=1e-12)
print('PASS every sample lag: FFT correlation agrees with complex direct sum')
