"""Essai réel du serveur Flask et du parcours complet dans Edge."""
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
    assert len(page.locator('.notes').evaluate("e=>getComputedStyle(e).gridTemplateColumns.split(' ')"))==(1 if largeur<701 else 2)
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
            navigateur = outil.chromium.launch(channel='msedge',headless=True)
            page = navigateur.new_page()
            for i,w in enumerate([1440,820,375]):
                verifier(page,w,i)
            navigateur.close()
    finally:
        if p.poll() is None:
            p.terminate()
        p.wait()
