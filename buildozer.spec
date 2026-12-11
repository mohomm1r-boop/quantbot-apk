
[app]

title = QuantBot India
package.name = quantbotindia
package.domain = org.quantbot

source.dir = .
source.include_exts = py,png,jpg,json
version = 1.0

requirements = python3==3.14.2,hostpython3==3.14.2,flask,werkzeug,jinja2,markupsafe,itsdangerous,click,blinker,numpy,requests,urllib3,idna,charset-normalizer==2.1.1,certifi

orientation = portrait
fullscreen = 0

android.permissions = INTERNET,WAKE_LOCK,FOREGROUND_SERVICE

android.api = 36
android.minapi = 24
android.ndk = 29
android.archs = arm64-v8a
android.accept_sdk_license = True
android.skip_update = True

p4a.bootstrap = webview
p4a.branch = develop
p4a.port = 5000

[buildozer]

log_level = 2
warn_on_root = 1
