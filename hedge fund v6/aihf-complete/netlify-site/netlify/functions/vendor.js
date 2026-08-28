/* Data-vendor proxy.
 *
 * The browser cannot hold the API key (a static bundle is public) and cannot
 * call the vendor directly (CORS). This function does both: it keeps the key
 * in the site's environment and forwards the request from the same origin.
 *
 * Set FINANCIAL_DATASETS_API_KEY in the site's environment variables.
 */

const VENDOR = "https://api.financialdatasets.ai";

// Only the endpoints the provider actually uses. An open forwarder would let
// anyone route arbitrary requests through your key.
const ALLOWED = new Set(["/prices/", "/financial-metrics/", "/news/", "/insider-trades/"]);

function json(status, body, extra) {
  return new Response(JSON.stringify(body), {
    status,
    headers: Object.assign(
      { "Content-Type": "application/json", "Cache-Control": "no-store" },
      extra || {}
    ),
  });
}

export default async (request) => {
  const key = process.env.FINANCIAL_DATASETS_API_KEY;
  if (!key) {
    return json(503, {
      error:
        "No FINANCIAL_DATASETS_API_KEY configured. Add it in Site configuration → " +
        "Environment variables, then redeploy.",
    });
  }

  const incoming = new URL(request.url);
  const path = incoming.searchParams.get("__path");
  if (!path || !ALLOWED.has(path)) {
    return json(400, { error: `unsupported vendor path: ${path || "(none)"}` });
  }

  const target = new URL(VENDOR + path);
  for (const [k, v] of incoming.searchParams) {
    if (k !== "__path") target.searchParams.set(k, v);
  }

  let upstream;
  try {
    upstream = await fetch(target.toString(), {
      headers: { "X-API-KEY": key },
      signal: AbortSignal.timeout(25000),
    });
  } catch (err) {
    return json(502, { error: `could not reach the data vendor: ${err.message}` });
  }

  const text = await upstream.text();
  // Pass the vendor's status through so the client can tell 401 from 429 from
  // a genuine empty result.
  return new Response(text, {
    status: upstream.status,
    headers: {
      "Content-Type": "application/json",
      // Vendor data for a past date never changes; today's does.
      "Cache-Control": "public, max-age=300",
    },
  });
};

export const config = { path: "/.netlify/functions/vendor" };
