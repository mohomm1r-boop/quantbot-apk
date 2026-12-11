
[app]

title = QuantBot India
package.name = quantbotindia
package.domain = org.quantbot

source.dir = .
source.include_exts = py,png,jpg,json
version = 1.0

requirements = python3,flask,werkzeug,jinja2,markupsafe,itsdangerous,click,blinker,numpy,requests,urllib3,idna,charset-normalizer,certifi

orientation = portrait
fullscreen = 0

android.permissions = INTERNET,WAKE_LOCK,FOREGROUND_SERVICE

android.api = 33
android.minapi = 24
android.archs = arm64-v8a
android.accept_sdk_license = True
android.skip_update = True

p4a.bootstrap = webview
p4a.port = 5000

[buildozer]

log_level = 2
warn_on_root = 1
