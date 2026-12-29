# Audit critique du projet initial et de la refonte

## Constat
Le ZIP initial est une application C++ LibTorch au marché électrique français, avec prix spot, variables RTE, calendrier, experts calme/turbulent et routage par probabilités de régime. Ce n'est pas encore le projet Monte Carlo demandé. Les résultats 2025 ne constituent pas une validation sur EDS contrôlées. Le cœur VP-SDE, MLP SiLU, perte de prédiction du bruit et signe du drift inverse sont cohérents avec le tutoriel fourni. La normalisation du dataset électrique est calculée sur la partie entraînement et les cibles chevauchant la frontière validation sont exclues : ces bonnes pratiques sont conservées. Le calcul CRPS et energy score du script initial utilise les estimateurs empiriques V-statistiques, repris ici. Le trainer C++ calcule l'intégrale beta par boucle et extraction scalaire CPU, inutilement coûteuse; le port vectorise ce calcul et emploie expm1 près de zéro. Les logs du sampler C++ sont trop fréquents pour une expérience massive. Le seed fixé dans le trainer initial ne garantit pas à lui seul l'initialisation du modèle. La nouvelle expérience fixe le seed avant construction et entraînement.

## Suppressions et choix
Les CSV, graphiques et scripts de backtest électrique, les régimes, les variables RTE/calendrier et le main électrique sont exclus du nouveau ZIP. Ils restent dans le ZIP original de l'utilisateur. Le noyau historique a été porté en Python/PyTorch. À la demande de l'utilisateur, les fichiers C++ de référence ont été retirés de cette archive; aucun build C++ n'est nécessaire. Le projet ne suppose pas que l'électricité soit un mauvais cas d'étude, seulement qu'elle n'est pas nécessaire au cahier des charges. L'horizon de 20 jours est un choix expérimental modifiable. Heston est un ajout proposé, non confirmé par le document scientifique manquant.

## Résultats réellement exécutés
Quatre tests unitaires ont réussi. Un pilote CPU a entraîné quatre réseaux (deux processus, deux conditionnements) avec 6000/800/64 trajectoires indépendantes train/val/test, 30 epochs, 200 pas inverses, 48 scénarios par contexte. Les scores suivants ne sont pas des résultats inventés ni une étude de convergence.

| Processus | Modèle | CRPS | Energy | Variogram | MMD² | Couverture 90% |
|---|---|---:|---:|---:|---:|---:|
| bs | oracle | 0.5886 | 3.2567 | 0.1774 | 0.0282 | 0.8602 |
| bs | empirical | 0.5856 | 3.2464 | 0.1774 | 0.0287 | 0.8680 |
| bs | conditional | 0.5926 | 3.2905 | 0.1809 | 0.0360 | 0.8016 |
| bs | unconditional | 0.5874 | 3.2651 | 0.1796 | 0.0312 | 0.8148 |
| heston | oracle | 0.5312 | 2.9475 | 0.1671 | 0.0256 | 0.8727 |
| heston | empirical | 0.5429 | 3.0108 | 0.1895 | 0.0466 | 0.8703 |
| heston | conditional | 0.5457 | 3.0242 | 0.1809 | 0.0484 | 0.8336 |
| heston | unconditional | 0.5432 | 3.0096 | 0.1865 | 0.0472 | 0.8609 |

## Interprétation et limites
Black–Scholes à paramètres constants implique des log-rendements indépendants : le conditionnement n'a pas de valeur théorique. Le benchmark empirique et l'oracle doivent être pris au sérieux, même s'ils battent le réseau. Heston introduit une volatilité latente; le passé peut être informatif sans identifier parfaitement l'état. L'oracle Heston connaît cet état et ne constitue donc pas une référence conditionnelle à information égale. La MMD utilisée est une proposition explicite, non la formule officielle non fournie. Une seule seed et 64 contextes ne suffisent pas pour conclure à une supériorité statistique. Il faut répéter les expériences, étudier la convergence en pas inverse et en taille de données, et éventuellement construire un filtre de variance pour une référence observable Heston. Aucun résultat de robustesse ni de RL n'est revendiqué. Le rapport final n'est pas inclus; les résultats du pilote ne doivent pas être présentés comme une validation définitive. Les tests ne couvrent pas toute la chaîne mathématique. La priorité est de récupérer le document scientifique, vérifier la MMD exacte et les EDS autorisées, puis lancer les expériences finales.

## Empirical extension audit

Added chronological S&P 500 pipeline, Gaussian and GARCH baselines, joint context/path kernel diagnostic, actual index-level fan chart, cache and explicit data validation. Six unit tests pass; end-to-end market smoke test uses synthetic fixture outside the archive. No real-data results claimed. GARCH uses finite-context filtering initialized at training variance, not full historical filtering. The joint MMD uses a biased estimator and dependent contexts; it is descriptive, not a calibrated hypothesis test. The professor's exact metric remains unverified. No final empirical report is supplied without observations.
