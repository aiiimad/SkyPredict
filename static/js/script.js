"use strict";
const $ = selector => document.querySelector(selector);
const form = $("form");
const sections = [...document.querySelectorAll("section")];
const steps = [...document.querySelectorAll("li")];
const examples = JSON.parse($("#profiles").textContent);
const error = $("[role=alert]");
const percent = n => n.toLocaleString("fr-FR",{style:"percent",minimumFractionDigits:2,maximumFractionDigits:2});
let step = 0;
let fresh = false;
let pending = null;
history.replaceState({step},"");

function show(index,record = true) {
  if (record && index !== step) history.pushState({step:index},"");
  step = index;
  error.textContent = "";
  sections.forEach((section,i) => {
    section.hidden = i !== step;
    steps[i].classList.toggle("done",i < step);
    if (i === step) steps[i].setAttribute("aria-current","step");
    else steps[i].removeAttribute("aria-current");
  });
  sections[index].querySelector("h2").focus({preventScroll:true});
  document.body.dataset.step = step;
  $("#legend").hidden = step !== 2;
  if (step !== 2) $(".cabin").style.setProperty("--open",1);
  if (step === 2) scrollTo(0,0);
  else $("main").scrollIntoView({block:"start"});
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
    fresh = false;
    error.textContent = "";
  };
});
form.oninput = () => { highlight(null); fresh = false; error.textContent = ""; };
$("#back").onclick = () => show(0);
$("#edit").onclick = () => show(0);
form.onreset = () => { highlight(null); fresh = false; show(0); };

const complete = section => [...section.querySelectorAll("input,select")].every(f => f.validity.valid);
window.onpopstate = event => {
  pending?.abort();
  let target = event.state?.step ?? 0;
  if (target === 2 && !fresh) target = 1;
  if (target && !complete(sections[0])) target = 0;
  show(target,false);
};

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

function factors(list) {
  const max = Math.max(...list.map(f => Math.abs(f.effet)));
  $("#factors").replaceChildren(...list.map(f => {
    const row = document.createElement("div");
    const name = document.createElement("dt");
    const effect = document.createElement("dd");
    const text = document.createElement("span");
    const bar = document.createElement("i");
    name.textContent = f.variable + " : " + f.valeur;
    text.textContent = f.effet > 0 ? "augmente" : "réduit";
    text.className = "sr";
    row.className = f.effet > 0 ? "up" : "down";
    bar.style.width = 100*Math.abs(f.effet)/max + "%";
    effect.append(text,bar);
    row.append(name,effect);
    return row;
  }));
}

function result(data) {
  const p = data.satisfaction;
  $("#result h2").textContent = data.resultat;
  $(".score strong").textContent = percent(p);
  $("output").textContent = percent(data.neutralite_ou_insatisfaction);
  $("#why").textContent = Math.abs(p-.5)<.05
    ? "La probabilité est proche du seuil de 50 %. La décision est incertaine."
    : "Le modèle estime que la satisfaction est " + (data.classe ? "plus" : "moins") + " probable que la neutralité ou l’insatisfaction.";
  $("#warning").hidden = !data.alerte;
  $("#warning").textContent = data.alerte || "";
  factors(data.facteurs);
  fresh = true;
  $(".cabin").classList.add("closed");
  show(2);
  requestAnimationFrame(() => requestAnimationFrame(() => {
    $(".cabin").classList.remove("closed");
    $(".cabin").style.setProperty("--open",p);
  }));
}

form.onsubmit = async event => {
  event.preventDefault();
  if (step === 2 || form.inert || !valid(sections[step])) return;
  if (!step) return show(1);
  const fields = {};
  for (const [key,value] of new FormData(form)) {
    fields[key] = Number.isNaN(Number(value)) ? value : Number(value);
  }
  const request = pending = new AbortController();
  form.inert = true;
  form.setAttribute("aria-busy","true");
  $("#send img").hidden = false;
  try {
    const response = await fetch("/predict",{
      method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify(fields),signal:AbortSignal.any([request.signal,AbortSignal.timeout(15000)])
    });
    const data = await response.json();
    if (response.ok) result(data);
    else error.textContent = data.erreur;
  } catch {
    if (!request.signal.aborted) error.textContent = "Impossible de joindre le serveur. Vérifiez la connexion locale puis réessayez.";
  } finally {
    form.inert = false;
    form.removeAttribute("aria-busy");
    pending = null;
    $("#send img").hidden = true;
    if (step === 2) $("#result h2").focus({preventScroll:true});
  }
};
