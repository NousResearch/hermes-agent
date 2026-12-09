// CodeQL detection canaries for the selected JavaScript queries. Never loaded.
// `EXPECT ALERT` functions must be flagged; `EXPECT CLEAN` functions must not.
const express = require('express')

const app = express()
const settings = {}

// EXPECT ALERT (js/remote-property-injection): a request value names the property written.
app.get('/canary/set', function remotePropertyWrite(req, res) {
  settings[req.query.name] = req.query.value
  res.send('ok')
})

// EXPECT CLEAN: the property name is fixed.
app.get('/canary/set-fixed', function fixedPropertyWrite(req, res) {
  settings.theme = req.query.value
  res.send('ok')
})

// EXPECT ALERT (js/missing-origin-check): message handler acts on data from any origin.
function listenWithoutOriginCheck() {
  window.addEventListener('message', function unchecked(event) {
    document.location.href = event.data.next
  })
}

// EXPECT CLEAN: the origin is checked first.
function listenWithOriginCheck() {
  window.addEventListener('message', function checked(event) {
    if (event.origin !== 'https://app.example.com') {
      return
    }
    document.location.href = event.data.next
  })
}

module.exports = { app, listenWithoutOriginCheck, listenWithOriginCheck }
