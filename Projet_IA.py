import numpy as np
import matplotlib.pyplot as plt


x_train = np.array([
    0.09291784, 0.46809093, 0.93089486, 0.67612654, 0.73441752,
    0.86847339, 0.49873225, 0.51083168, 0.18343972, 0.99380898,
    0.27840809, 0.38028817, 0.12055708, 0.56715537, 0.92005746,
    0.77072270, 0.85278176, 0.05315950, 0.87168699, 0.58858043
])
y_train = np.array([
    0, 1, 1, 0, 0,
    1, 1, 0, 0, 1,
    0, 1, 0, 1, 1,
    0, 1, 0, 1, 1
], dtype=np.float64)


beta0 = np.array([0.3, -1.0, -0.5])      
omega0 = np.array([-1.0, 1.8, 0.65])     


beta1_init = 2.6                         
omega1 = np.array([-24.0, -8.0, 50.0])    




def relu(z):
    return np.maximum(0.0, z)

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def forward_hidden(x):
    """
    x: numpy array of shape (N,)
    returns h(x): shape (N, 3)
    """
    
    z = omega0 * x[:, None] + beta0[None, :]
    h = relu(z)
    return h

def forward_output(h, beta1):
    """
    h: shape (N, 3)
    returns f(x): shape (N,)
    """
    return h @ omega1 + beta1

def predict_proba(x, beta1):
    """
    x: shape (N,)
    returns lambda(x) = P(y=1|x): shape (N,)
    """
    h = forward_hidden(x)
    f = forward_output(h, beta1)
    lam = sigmoid(f)
    return lam, f

def dataset_likelihood(x, y, beta1, eps=1e-15):
    """
    Compute likelihood and log-likelihood of the dataset
    for a given beta1.
    Returns (L, logL, NLL).
    """
    lam, _ = predict_proba(x, beta1)
   
    lam = np.clip(lam, eps, 1.0 - eps)
    
    p = lam**y * (1.0 - lam)**(1.0 - y)
  
    L = np.prod(p)
    
    logL = np.sum(np.log(p))
 
    NLL = -logL
    return L, logL, NLL



x_grid = np.linspace(0.0, 1.0, 101)
lam_grid, f_grid = predict_proba(x_grid, beta1_init)

plt.figure(figsize=(10, 4))


plt.subplot(1, 2, 1)
plt.plot(x_grid, f_grid, label='f(x)')
plt.title("Linear output f(x)")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(True)
plt.legend()


plt.subplot(1, 2, 2)
plt.plot(x_grid, lam_grid, label='sigmoid(f(x))')
plt.scatter(x_train, y_train, c='k', s=20, label='Training data')
plt.title("Sigmoid(f(x)) and training points")
plt.xlabel("x")
plt.ylabel("P(y=1|x)")
plt.ylim(-0.05, 1.05)
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.show()




L_init, logL_init, NLL_init = dataset_likelihood(x_train, y_train, beta1_init)
print(f"beta1 = {beta1_init}")
print(f"Likelihood L = {L_init:.3e}")
print(f"Log-likelihood logL = {logL_init:.6f}")
print(f"Negative log-likelihood NLL = {NLL_init:.6f}")





beta1_values = np.linspace(-10.0, 10.0, 401)  
likelihoods = []
log_likelihoods = []
nll_values = []

for b1 in beta1_values:
    L, logL, NLL = dataset_likelihood(x_train, y_train, b1)
    likelihoods.append(L)
    log_likelihoods.append(logL)
    nll_values.append(NLL)

likelihoods = np.array(likelihoods)
log_likelihoods = np.array(log_likelihoods)
nll_values = np.array(nll_values)


idx_maxL = np.argmax(likelihoods)
idx_minNLL = np.argmin(nll_values)
beta1_maxL = beta1_values[idx_maxL]
beta1_minNLL = beta1_values[idx_minNLL]

print("\nFrom sweep over beta1:")
print(f"beta1 that maximizes likelihood ≈ {beta1_maxL:.3f}")
print(f"beta1 that minimizes NLL      ≈ {beta1_minNLL:.3f}")


plt.figure(figsize=(10, 4))


plt.subplot(1, 2, 1)
plt.plot(beta1_values, likelihoods)
plt.title("Likelihood vs beta1")
plt.xlabel("beta1")
plt.ylabel("Likelihood L(beta1)")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(beta1_values, nll_values)
plt.title("Negative log-likelihood vs beta1")
plt.xlabel("beta1")
plt.ylabel("NLL(beta1)")
plt.grid(True)

plt.tight_layout()
plt.show()
