"""Interface locale de prédiction après vol."""
import math
from flask import Flask, jsonify, render_template, request
from src.predict import model, metadata, predict, facteurs
from src.traductions import CAT, NUM, RATING, COLS, CLASSES, fr, table

ALERTE_WIFI = ("Le Wi-Fi est noté 0 (non applicable). Dans les données d’apprentissage, 99,7 % de ces passagers "
               "sont satisfaits. Le résultat peut refléter cette particularité plutôt que la qualité du voyage.")

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16384
meta = metadata()
pipeline = model()
if (list(pipeline.classes_) != [0, 1] or meta['features'] != COLS
        or list(pipeline[1].feature_names_in_) != COLS
        or meta['target'] != {'neutral or dissatisfied': 0, 'satisfied': 1}):
    raise RuntimeError("Le modèle chargé ne correspond pas aux variables ou aux classes attendues.")

profils = table('exemples').iloc[[0, 1, 4]][COLS].to_dict('records')
bornes = {c: (meta['minimum'].get(c, int(c in NUM[:2])),
              5 if c in RATING else 120 if c == 'age' else 1000000)
          for c in NUM + RATING}


@app.get('/')
def accueil():
    return render_template('index.html', fr=fr, profils=profils, categories=meta['categories'],
                           champs=['age', *CAT, *NUM[1:]], services=RATING, bornes=bornes)


@app.get('/health')
def sante():
    return jsonify(etat='opérationnel', modele=meta['model'])


@app.errorhandler(413)
def taille(_):
    return jsonify(erreur='La requête dépasse la taille autorisée.'), 413


@app.post('/predict')
def prediction():
    try:
        x = request.get_json(silent=True)
    except RecursionError:  # JSON trop imbriqué
        x = None
    if not isinstance(x, dict) or set(x) != set(COLS):
        return jsonify(erreur='Renseignez les 22 champs du formulaire sans ajouter de colonne.'), 400
    for c in CAT:
        if x[c] not in meta['categories'][c]:
            return jsonify(erreur=f'Choisissez une valeur proposée pour « {fr(c)} ».'), 400
    for c, (lo, hi) in bornes.items():
        v = x[c]
        if type(v) not in (int, float) or not lo <= v <= hi or v % 1:
            return jsonify(erreur=f'« {fr(c)} » doit être un entier entre {lo} et {hi}.'), 400
    try:
        ligne = predict(x, pipeline)
        classe = int(pipeline.predict(ligne[COLS])[0])
        p = float(ligne.satisfied.iloc[0])
        if not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError()
        return jsonify(classe=classe, resultat='Passager ' + CLASSES[classe].lower(),
                       satisfaction=p, neutralite_ou_insatisfaction=1-p,
                       facteurs=facteurs(pipeline, ligne[COLS]),
                       alerte=ALERTE_WIFI if x['inflight_wifi_service'] == 0 else None)
    except Exception:
        app.logger.exception('Échec de la prédiction')
        return jsonify(erreur='Prédiction indisponible. Vérifiez le modèle local.'), 500


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
