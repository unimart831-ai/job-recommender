import re
from django import forms
from django.contrib.auth import password_validation
from django.contrib.auth.forms import AuthenticationForm
from django.contrib.auth.models import User
from django.core.exceptions import ValidationError
from .models import CandidateProfile
class CareerLoginForm(AuthenticationForm):
    error_messages={
        "invalid_login":"That email and password don't match.",
        "inactive":"This account is inactive.",
    }
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.fields["username"].label="Email"
        self.fields["username"].widget.attrs.pop("autofocus",None)
        self.fields["username"].widget.attrs.update({
            "placeholder":"you@email.com","spellcheck":"false","autocomplete":"email",
        })
        self.fields["password"].widget.attrs.update({"placeholder":"Your password","autocomplete":"current-password"})
    def clean(self):
        login_value=self.cleaned_data.get("username")
        if login_value and "@" in login_value:
            account=User.objects.filter(email__iexact=login_value.strip()).first()
            if account:
                self.cleaned_data["username"]=account.get_username()
        return super().clean()
    def get_invalid_login_error(self):
        return ValidationError(self.error_messages["invalid_login"],code="invalid_login")

def username_from_email(email):
    local=email.split("@",1)[0].lower()
    base=re.sub(r"[^\w.@+-]","",local)[:140] or "member"
    candidate=base
    suffix=1
    while User.objects.filter(username=candidate).exists():
        suffix+=1
        candidate=f"{base[:130]}{suffix}"
    return candidate

class RegisterForm(forms.ModelForm):
    name=forms.CharField(max_length=150,label="Name")
    password=forms.CharField(label="Password",strip=False,widget=forms.PasswordInput)
    class Meta:
        model=User
        fields=("email",)
        labels={"email":"Email"}
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.fields["email"].required=True
        self.order_fields(["name","email","password"])
        self.fields["name"].widget.attrs.update({"placeholder":"Your name","autocomplete":"name","spellcheck":"false"})
        self.fields["email"].widget.attrs.update({"placeholder":"you@email.com","autocomplete":"email","spellcheck":"false"})
        self.fields["password"].widget.attrs.update({"placeholder":"Create a password","autocomplete":"new-password"})
    def clean_name(self):
        name=" ".join(self.cleaned_data["name"].split())
        if not name:
            raise forms.ValidationError("Enter your name.")
        return name
    def clean_email(self):
        email=self.cleaned_data["email"].strip().lower()
        if User.objects.filter(email__iexact=email).exists():
            raise forms.ValidationError("An account with this email already exists.")
        return email
    def clean_password(self):
        password=self.cleaned_data.get("password")
        if password:
            try:
                password_validation.validate_password(password)
            except ValidationError as error:
                raise forms.ValidationError(error.messages)
        return password
    def save(self,commit=True):
        user=super().save(commit=False)
        parts=self.cleaned_data["name"].split(" ",1)
        user.first_name=parts[0][:150]
        user.last_name=parts[1][:150] if len(parts)>1 else ""
        user.email=self.cleaned_data["email"]
        user.username=username_from_email(user.email)
        user.set_password(self.cleaned_data["password"])
        if commit:
            user.save()
            CandidateProfile.objects.get_or_create(user=user)
        return user
class ProfileForm(forms.ModelForm):
    class Meta:
        model=CandidateProfile
        fields=("headline","location","skills","education","experience","bio")
        widgets={field:forms.Textarea(attrs={"rows":4}) for field in ("skills","education","experience","bio")}
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        placeholders={
            "headline":"The role you are aiming for",
            "location":"City or remote",
            "skills":"Python, writing, project coordination",
            "education":"School, programme, or qualification",
            "experience":"Roles and work you have done",
            "bio":"A short note about the work you want",
        }
        for name,placeholder in placeholders.items():
            self.fields[name].widget.attrs.setdefault("placeholder",placeholder)
