// Registered only under parallel/. No request storage or third-party interception.
self.addEventListener('fetch', (event) => {
  const { request } = event
  if (
    !request.url.startsWith(self.registration.scope) ||
    !['document', 'worker'].includes(request.destination)
  )
    return
  event.respondWith(
    (async () => {
      const r = await fetch(request)
      if (!r.ok || r.redirected) return r
      const headers = new Headers(r.headers)
      headers.set('Cross-Origin-Opener-Policy', 'same-origin')
      headers.set('Cross-Origin-Embedder-Policy', 'require-corp')
      return new Response(r.body, { status: r.status, headers })
    })(),
  )
})
