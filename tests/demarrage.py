"""Essai réel du serveur Flask et du parcours complet dans Edge ou Chrome."""
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
url = 'http://127.0.0.1:5000'


def verifier(page, largeur, exemple):
    page.set_viewport_size({'width':largeur,'height':900})
    page.goto(url)
    page.set_default_timeout(6000)
    def largeur_ok():
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth && document.querySelector('main').scrollWidth <= document.querySelector('main').clientWidth")
    largeur_ok()
    page.click('button.primary')
    assert page.locator('[role=alert]').inner_text()
    page.click(f'[data-profile="{exemple}"]')
    page.click('button.primary')
    page.wait_for_selector('.notes')
    largeur_ok()
    assert page.locator('.seats').evaluate_all("r=>r.every(s=>new Set([...s.children].map(e=>e.offsetTop)).size===1)")
    page.click('#back')
    age = page.input_value('[name=age]')
    page.click('button.primary')
    with page.expect_response('**/predict') as requete:
        page.click('#send')
    rep = requete.value.json()
    page.wait_for_selector('#result')
    assert page.inner_text('#result h2')==rep['resultat']
    largeur_ok()
    page.click('#edit')
    assert page.input_value('[name=age]')==age
    page.click('button.primary')
    page.click('#send')
    page.click('[type=reset]')
    assert page.input_value('[name=age]')=='' and not page.locator('input:checked').count()
    print(largeur,rep['resultat'],rep['satisfaction'],flush=True)


def historique(page):
    """Le bouton Retour du navigateur parcourt les étapes sans perdre la saisie."""
    titre = lambda: page.inner_text('section:not([hidden]) h2')
    page.goto(url)
    page.click('[data-profile="2"]')
    age = page.input_value('[name=age]')
    page.click('button.primary')
    page.go_back()
    page.wait_for_selector('.notes',state='hidden')
    assert page.url.startswith(url) and page.input_value('[name=age]')==age
    page.go_forward()
    page.wait_for_selector('.notes')
    page.check('[name=inflight_wifi_service][value="0"]')
    page.click('#send')
    page.wait_for_selector('#warning')
    assert page.evaluate('scrollY')==0  # le résultat s'affiche depuis le haut
    page.wait_for_function("+getComputedStyle(document.querySelector('.cabin')).getPropertyValue('--open')>.9")
    page.go_back()
    page.wait_for_selector('.notes')
    page.go_forward()
    page.wait_for_selector('#result')
    page.go_back()
    page.check('[name=inflight_wifi_service][value="4"]')
    page.go_forward()
    page.wait_for_timeout(200)
    assert titre()=='Évaluation des services'  # résultat périmé, jamais réaffiché
    page.click('#back')
    page.wait_for_selector('.notes',state='hidden',timeout=1500)
    page.click('button.primary')
    page.click('#send')
    page.wait_for_selector('#result')
    assert not page.is_visible('#warning')
    page.click('[type=reset]')
    page.go_back()
    page.wait_for_timeout(200)
    assert titre().startswith('Le passager')


def attente(page):
    """Indicateur pendant l'envoi, et retour arrière qui annule la requête."""
    page.goto(url)
    page.click('[data-profile="0"]')
    page.click('button.primary')
    requetes = []
    page.route('**/predict',requetes.append)
    page.click('#send')
    page.wait_for_selector('form[aria-busy=true]')
    assert page.is_visible('#send img')
    page.go_back()
    page.wait_for_selector('form:not([aria-busy])')
    page.unroute('**/predict')
    assert page.input_value('[name=age]') and not page.inner_text('main').count('Impossible')
    page.click('button.primary')
    page.click('#send')
    page.wait_for_selector('#result')


def ouvrir(outil):
    for canal in ['msedge','chrome']:
        try:
            return outil.chromium.launch(channel=canal,headless=True)
        except Exception:
            print(canal,'introuvable',flush=True)
    raise RuntimeError('Installez Microsoft Edge ou Google Chrome')


if __name__=='__main__':
    p = subprocess.Popen([sys.executable,'app.py'],cwd=root)
    try:
        for _ in range(50):
            if p.poll() is not None:
                raise RuntimeError('Arrêt du serveur Flask')
            try:
                with urllib.request.urlopen(url+'/health',timeout=2) as r:
                    assert r.status==200
                    break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError('Serveur inaccessible')
        with sync_playwright() as outil:
            navigateur = ouvrir(outil)
            page = navigateur.new_page()
            for i,w in enumerate([1440,820,375]):
                verifier(page,w,i)
            historique(page)
            attente(page)
            print('Retour, avertissement et attente vérifiés',flush=True)
            navigateur.close()
    finally:
        if p.poll() is None:
            p.terminate()
        p.wait()
