import { useEffect, useState } from "react";
import Page from "../components/Page.jsx";
import DataTable from "../components/DataTable.jsx";
import { useApi } from "../api/useApi.js";

const money = (v) => "£" + Number(v).toLocaleString("en", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const short = (id) => <span title={id}>{id.length > 12 ? id.slice(0, 8) + "…" : id}</span>;

export default function Orders() {
  const [q, setQ] = useState("");
  const [dq, setDq] = useState("");
  const [state, setState] = useState("");
  const countries = useApi("/api/orders/countries").data ?? [];
  useEffect(() => { const t = setTimeout(() => setDq(q), 300); return () => clearTimeout(t); }, [q]);
  const params = `limit=200${dq ? `&q=${encodeURIComponent(dq)}` : ""}${state ? `&state=${encodeURIComponent(state)}` : ""}`;
  const { data, demo, loading, error } = useApi(`/api/orders?${params}`);

  const columns = [
    { key: "id", label: "Order", render: (r) => short(r.id) }, { key: "date", label: "Date" },
    { key: "customer", label: "Customer", render: (r) => short(r.customer) }, { key: "state", label: "Country" },
    { key: "items", label: "Items", num: true }, { key: "total", label: "Total", num: true, render: (r) => money(r.total) },
    { key: "status", label: "Status", render: (r) => <span className="pill">{r.status}</span> },
  ];
  return (
    <Page title="Orders" note="Most recent orders" demo={demo} loading={loading} error={error}>
      <div className="filters">
        <input className="search" type="search" placeholder="Search by order or customer ID" aria-label="Search orders" value={q} onChange={(e) => setQ(e.target.value)} />
        <label>Country<select value={state} onChange={(e) => setState(e.target.value)}><option value="">All countries</option>{countries.map((s) => <option key={s}>{s}</option>)}</select></label>
      </div>
      <div className="panel"><DataTable columns={columns} rows={data ?? []} /></div>
    </Page>
  );
}
