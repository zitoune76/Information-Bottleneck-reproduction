# Information Bottleneck

Ce projet, sous la supervision du Dr.Mary, vise à étudier la dynamique de l'information au cours de l'apprentissage d'un réseau de neurones en s'appuyant sur le cadre théorique de l'**Information Bottleneck** enoncé par Tishby.

L'objectif est de représenter l'évolution des différentes couches du réseau dans le **plan d'information**, défini par les deux quantités :

* **I(X;T)** : information mutuelle entre les données d'entrée `X` et la représentation interne `T` d'une couche ;
* **I(T;Y)** : information mutuelle entre la représentation interne `T` et la variable cible `Y`.

L'évolution de ces quantités au cours de l'entraînement permet d'étudier la manière dont les représentations internes du réseau se construisent et éventuellement se compressent.

## Architecture du réseau

Le réseau est implémenté avec **PyTorch** et comporte plusieurs couches entièrement connectées :


```text
10 → 7 → 5 → 4 → 3 → 2
```

La fonction d'activation utilisée dans les couches cachées est `Tanh` mais peut etre modifié en commentant les lignes lors de la création du modèle dans le code.

La fonction de coût est la **Cross Entropy** et l'optimisation est réalisée avec **SGD** et peut etre interchangé avec **ADAM**

## Données

Les données sont chargées à partir d'un fichier MATLAB :

```python
data = scipy.io.loadmat("var_u.mat")

X = data["F"].astype(np.float32)
y = data["y"].squeeze().astype(np.int64)
```

Le fichier `var_u.mat` contient :

* `F` : matrice contenant les données d'entrée ;
* `y` : vecteur contenant les classes associées aux observations.

Les données sont ensuite séparées en :

* **80 % pour l'entraînement** ;
* **20 % pour le test**.

## Plan d'information


```text
I(X;T)
  vs
I(T;Y)
```

Chaque point correspond à la représentation interne d'une couche du réseau à une étape donnée de l'apprentissage.

La couleur représente l'avancement des epochs.

Le programme produit deux visualisations :

1. les trajectoires de toutes les initialisations avec une forte transparence, accompagnées de leur moyenne ;
2. uniquement la trajectoire moyenne obtenue sur toutes les initialisations.

## Installation

Le projet nécessite Python 3.14.6 ainsi que les bibliothèques suivantes :
PyTorch 2.12.0
Numpy 1.26.4
scipy 1.8.0
matplotlib 3.5.1
## Exécution

Placer le fichier :

```text
var_u.mat
```

dans le même dossier que le programme.

Puis lancer :

```bash
MoyenneTishby.py
```

Le nom du fichier Python peut être adapté au nom utilisé dans le dépôt.

## Résultat


Ce travail s'inscrit dans le cadre de l'étude de l'**Information Bottleneck** appliqué aux réseaux de neurones profonds, notamment les travaux de Naftali Tishby et collaborateurs sur l'évolution des représentations internes au cours de l'apprentissage.
