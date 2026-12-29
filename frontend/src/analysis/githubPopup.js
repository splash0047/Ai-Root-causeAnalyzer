export async function githubPopup(api) {
  const popup = window.open('about:blank', 'rcaGithub', 'popup,width=760,height=790')
  if (!popup) throw Error('Allow a popup for GitHub authorization.')

  let keepOpen = false
  let channel
  let timer
  let closed
  try {
    const setup = await api('/github/start', {})
    channel = new BroadcastChannel('rootcause-' + setup.state)
    const pending = new Promise((resolve, reject) => {
      timer = setTimeout(() => reject(Error('Authorization expired. Try again.')), 600000)
      closed = setInterval(() => {
        if (popup.closed) reject(Error('GitHub authorization closed.'))
      }, 750)
      channel.onmessage = (event) => {
        if (event.data?.state === setup.state) resolve(event.data)
      }
    })
    if (setup.mode === 'register') {
      const form = document.createElement('form')
      const input = document.createElement('input')
      form.method = 'post'
      form.target = 'rcaGithub'
      form.action = 'https://github.com/settings/apps/new?state=' + encodeURIComponent(setup.state)
      input.name = 'manifest'
      input.type = 'hidden'
      input.value = JSON.stringify(setup.manifest)
      form.append(input)
      document.body.append(form)
      form.submit()
      form.remove()
    } else {
      popup.location.href =
        'https://github.com/login/oauth/authorize?' +
        new URLSearchParams({
          client_id: setup.client,
          redirect_uri: setup.redirect,
          state: setup.state,
        })
    }
    const result = await pending
    const reply = await api(
      '/github/finish',
      setup.challenge ? { ...result, challenge: setup.challenge } : result,
    )
    if (setup.mode === 'register' && /^[a-z0-9-]+$/i.test(reply.slug) && !popup.closed) {
      popup.location.replace('https://github.com/apps/' + reply.slug + '/installations/new')
      keepOpen = true
    }
    return reply
  } finally {
    clearTimeout(timer)
    clearInterval(closed)
    channel?.close()
    if (!keepOpen) popup.close()
  }
}
