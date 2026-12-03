# Analyse de sentiment en darija

[English](README.md) | **Français**

Ce projet classe de courts commentaires sur la vie scolaire, écrits en darija marocaine en caractères latins, en avis positifs ou négatifs. Réalisé individuellement par **Othmane Bouhddar** à l’ISGA, il compare un modèle linéaire à un petit réseau de neurones et propose une démonstration en ligne de commande.

## Lancer la démonstration

Depuis la racine du dépôt, créez un environnement virtuel et installez les dépendances. La procédure a été testée avec Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python darija_sentiment.py --comment "prof kaychra7 mzyan" --comment "l cours khayb bzaf"
```

La commande entraîne les trois variantes sur l’[échantillon fictif](examples/demo_comments.csv), les compare et affiche la classe prédite pour chaque commentaire avec la variante qui obtient le meilleur résultat sur ce jeu de test. Les scores de l’échantillon servent à vérifier le bon fonctionnement de la démo. Les résultats du projet universitaire ci-dessous proviennent d’un autre jeu de données.

```text
'prof kaychra7 mzyan' -> positive
'l cours khayb bzaf' -> negative
```

Pour utiliser un jeu de données que vous êtes autorisé à traiter, fournissez un CSV UTF-8 avec une colonne `text` et une colonne `label` contenant les valeurs `positive` ou `negative`.

```bash
python darija_sentiment.py --data /path/to/your-comments.csv --comment "tp 3awnni nfhem"
```

## Démarche et résultats du projet universitaire

1. Mettre les commentaires en minuscules et normaliser la ponctuation et les espaces, en conservant les chiffres utilisés dans l’écriture latine de la darija.
2. Répartir les données en jeux d’entraînement (80 %) et de test (20 %) en conservant les proportions des classes. Ajuster la vectorisation TF-IDF uniquement sur les textes d’entraînement.
3. Comparer une régression logistique avec unigrammes, une régression logistique avec unigrammes et bigrammes, puis un perceptron multicouche (MLP) avec les mêmes unigrammes et bigrammes.

Le [notebook du projet](notebooks/darija_sentiment.ipynb) utilise le [jeu de données d’origine](data/darijadata.csv) de 202 commentaires, répartis à parts égales entre les deux classes, avec 41 exemples réservés au test.

| Modèle | Taux de bonnes classifications sur le jeu de test |
| --- | ---: |
| TF-IDF + régression logistique (unigrammes) | 73,2 % |
| TF-IDF + régression logistique (unigrammes et bigrammes) | 75,6 % |
| TF-IDF + MLP (unigrammes et bigrammes) | 65,9 % |

La régression logistique avec unigrammes et bigrammes a été retenue pour la démonstration interactive du projet. Le même petit jeu de test a servi à comparer les variantes, ce qui rend ces résultats exploratoires. Le prétraitement est conçu pour la darija en caractères latins et les commentaires portent principalement sur la vie scolaire.

Ouvrez le notebook dans Jupyter après avoir installé les dépendances du projet. Pour entraîner les modèles sur le même CSV en ligne de commande, exécutez `python darija_sentiment.py --data data/darijadata.csv`. Les paramètres d’entraînement diffèrent entre le notebook et le script. Le notebook enregistre ses modèles localement.
