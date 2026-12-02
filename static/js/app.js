document.addEventListener("DOMContentLoaded",()=>{
  document.querySelectorAll("[data-confirm]").forEach(el=>{
    el.addEventListener("click",event=>{
      if(!window.confirm(el.dataset.confirm)) event.preventDefault();
    });
  });
  document.querySelectorAll("input,textarea").forEach(el=>{
    el.addEventListener("input",()=>el.classList.toggle("has-value",!!el.value));
  });
  document.querySelectorAll("[data-toggle-password]").forEach(button=>{
    const input=button.parentElement.querySelector("input");
    if(!input) return;
    button.addEventListener("click",()=>{
      const showing=input.type==="password";
      input.type=showing?"text":"password";
      button.classList.toggle("is-visible",showing);
      button.setAttribute("aria-pressed",showing?"true":"false");
      button.setAttribute("aria-label",showing?"Hide password":"Show password");
    });
  });
});
