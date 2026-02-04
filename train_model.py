import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

print("⏳ Chargement des données...")
# 1. Chargement des données
try:
    df = pd.read_csv('Crop_recommendation.csv')
except FileNotFoundError:
    print("❌ Erreur : Le fichier 'Crop_recommendation.csv' est introuvable.")
    exit()

# 2. Préparation
X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
y = df['label']

# 3. Entraînement
print("🧠 Entraînement du modèle en cours...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Sauvegarde
print("💾 Sauvegarde du modèle...")
with open('plantwise_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ SUCCÈS ! Le fichier 'plantwise_model.pkl' a été généré correctement.")