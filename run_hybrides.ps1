# Entraîne puis quantifie les 3 modèles hybrides, l'un après l'autre.
# Usage (dans le dossier du projet, .venv activé) :  .\run_hybrides.ps1
foreach ($m in "hybrid_temporal", "hybrid_channel", "hybrid_pool") {
    python scripts/train.py --model $m
    python scripts/quantize.py --name $m
}
