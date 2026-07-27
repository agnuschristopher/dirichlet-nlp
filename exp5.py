from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np
import matplotlib.pyplot as plt

data = fetch_20newsgroups(
    subset='train',
    categories=['sci.space', 'comp.graphics', 'rec.sport.baseball'],
    remove=('headers', 'footers', 'quotes')
)

vectorizer = CountVectorizer(stop_words='english', max_features=1000)
X = vectorizer.fit_transform(data.data)

words = np.array(vectorizer.get_feature_names_out())
counts = np.asarray(X.sum(axis=0)).ravel()

N = counts.sum()
V = len(counts)

theta_mle = counts / N

alphas = [0.5, 1, 2, 5]
theta_map = {
    a: (counts + a - 1) / (N + V * (a - 1))
    for a in alphas
}


top = np.argsort(theta_mle)[-10:][::-1]

print("\nTop 10 Words")
print("-" * 40)
print(f"{'Word':15s} {'MLE':>10s}", end="")

for a in alphas:
    print(f" {'MAP('+str(a)+')':>12s}", end="")

print()

for i in top:
    print(f"{words[i]:15s} {theta_mle[i]:10.6f}", end="")
    for a in alphas:
        print(f" {theta_map[a][i]:12.6f}", end="")
    print()

x = np.arange(len(top))
width = 0.16
plt.figure(figsize=(10,5))
plt.bar(x-2*width, theta_mle[top], width, label="MLE")

for j, a in enumerate(alphas):plt.bar(x+(j-1)*width,theta_map[a][top],width,label=f"MAP α={a}")

plt.xticks(x, words[top], rotation=45)
plt.ylabel("Probability")
plt.title("MLE vs MAP Estimates")
plt.legend()
plt.tight_layout()
plt.show()

entropy = [-np.sum(theta_mle*np.log(theta_mle+1e-12))]

for a in alphas:
    p = theta_map[a]
    entropy.append(-np.sum(p*np.log(p+1e-12)))

plt.figure(figsize=(6,4))
plt.plot(["MLE"]+[f"{a}" for a in alphas],entropy,marker="o",linewidth=2)

plt.xlabel("Dirichlet Prior (α)")
plt.ylabel("Entropy")
plt.title("Effect of Dirichlet Prior")
plt.grid(True)
plt.show()