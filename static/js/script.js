"use strict";
const $ = selector => document.querySelector(selector);
const form = $("form");
const sections = [...document.querySelectorAll("section")];
const steps = [...document.querySelectorAll("li")];
const examples = JSON.parse($("#profiles").textContent);
const error = $("[role=alert]");
const percent = n => n.toLocaleString("fr-FR",{style:"percent",minimumFractionDigits:2,maximumFractionDigits:2});
let step = 0;

function show(index) {
  step = index;
  error.textContent = "";
  sections.forEach((section,i) => {
    section.hidden = i !== step;
    steps[i].classList.toggle("done",i < step);
    if (i === step) steps[i].setAttribute("aria-current","step");
    else steps[i].removeAttribute("aria-current");
  });
  sections[index].querySelector("h2").focus({preventScroll:true});
  $("main").scrollIntoView({block:"start"});
}

function highlight(selected) {
  document.querySelectorAll("[data-profile]").forEach(b => b.setAttribute("aria-pressed",b === selected));
}

document.querySelectorAll("[data-profile]").forEach(button => {
  button.onclick = () => {
    for (const [key,value] of Object.entries(examples[button.dataset.profile])) {
      form.elements.namedItem(key).value = String(value);
    }
    highlight(button);
    error.textContent = "";
  };
});
form.oninput = () => { highlight(null); error.textContent = ""; };
$("#back").onclick = () => show(0);
$("#edit").onclick = () => show(0);
form.onreset = () => { highlight(null); show(0); };

function valid(section) {
  for (const field of section.querySelectorAll("input,select")) {
    if (field.validity.valid) continue;
    const label = field.closest("fieldset")?.querySelector("legend") || field.closest("label");
    const name = label.firstChild.textContent.trim();
    error.textContent = field.type === "number"
      ? name + " · Saisissez un entier entre " + field.min + " et " + field.max + "."
      : "Faites un choix pour « " + name + " ».";
    field.focus();
    field.scrollIntoView({block:"center"});
    return false;
  }
  return true;
}

function result(data) {
  const p = data.satisfaction;
  $("#result").classList.toggle("negative",data.classe === 0);
  $("#result h2").textContent = data.resultat;
  $(".meter strong").textContent = percent(p);
  $("output").textContent = percent(data.neutralite_ou_insatisfaction);
  $("#why").textContent = Math.abs(p-.5)<.05
    ? "La probabilité est proche du seuil de 50 %. La décision est incertaine."
    : "Le modèle estime que la satisfaction est " + (data.classe ? "plus" : "moins") + " probable que la neutralité ou l’insatisfaction.";
  $("#arc").style.strokeDashoffset = 100;
  show(2);
  requestAnimationFrame(() => requestAnimationFrame(() => {
    $("#arc").style.strokeDashoffset = 100*(1-p);
  }));
}

form.onsubmit = async event => {
  event.preventDefault();
  if (step === 2 || form.inert || !valid(sections[step])) return;
  if (!step) return show(1);
  const fields = {};
  for (const [key,value] of new FormData(form)) {
    fields[key] = form.elements.namedItem(key).tagName === "SELECT" || key === "gender" ? value : Number(value);
  }
  form.inert = true;
  form.setAttribute("aria-busy","true");
  $("#send img").hidden = false;
  try {
    const response = await fetch("/predict",{
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify(fields),signal:AbortSignal.timeout(15000)
    });
    const data = await response.json();
    if (response.ok) result(data);
    else error.textContent = data.erreur;
  } catch {
    error.textContent = "Impossible de joindre le serveur. Vérifiez la connexion locale puis réessayez.";
  } finally {
    form.inert = false;
    form.removeAttribute("aria-busy");
    $("#send img").hidden = true;
    if (step === 2) $("#result h2").focus({preventScroll:true});
  }
};
