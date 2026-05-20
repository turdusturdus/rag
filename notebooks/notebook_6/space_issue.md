Tak, to jest jednoznaczne: **Vast utworzył tę instancję z `disk_space = 12.5 GB`**, mimo że notebook w `create_body` miał `disk: 180`.

Najważniejsze pola z Twojego outputu:

```json
"disk_space": 12.5,
"storage_cost": 0.4000000000000001,
"storage_total_cost": 0.006944444444444446,
"dph_base": 0.36000000000000004,
"dph_total": 0.36694444444444446
```

To dokładnie tłumaczy UI:

```text
12.50 GB Disk
$0.007/hr
$5.001/mo
```

Czyli **$0.007/hr to koszt dysku 12.5 GB**, a GPU nadal kosztuje około **$0.36/hr**. Wcześniejszy „Total Cost $0.007/hr” w UI wyglądało myląco albo pokazywało tylko storage breakdown, bo API pokazuje `dph_total = 0.366944...`.

Z dokumentacji Vast: pole API `disk` przy tworzeniu instancji oznacza „Size of local disk partition (in GB)” ([Vast.ai Documentation][1]). Vast opisuje też, że rozmiar dysku ustala się przy tworzeniu instancji i potem nie da się go zmienić; domyślny rozmiar instancji to około 10 GB ([Vast.ai Documentation][2]). FAQ potwierdza, że po utworzeniu instancji rozmiaru dysku nie da się zwiększyć — trzeba utworzyć nową instancję z większym dyskiem ([Vast.ai Documentation][3]).

Najbardziej podejrzane w Twoim notebooku jest to, że w API wysyłasz:

```python
"env": H1_ONSTART_ENV
```

czyli **słownik**, a dokumentacja endpointu pokazuje, że `env` powinno być stringiem w stylu Docker flags, np. `"-e A=B -e C=D -p 8000:8000"` ([Vast.ai Documentation][1]). To nie musi bezpośrednio tłumaczyć ignorowania `disk`, ale oznacza, że body requestu nie jest w pełni zgodne ze schematem Vast. API mogło część pól przyjąć, część zignorować albo zastosować domyślny/template’owy rozmiar dysku.

Najprostszy praktyczny fix: **po utworzeniu instancji od razu waliduj `disk_space` i kasuj złą instancję**.

Dodaj po `new_contract` coś w tym stylu:

```python
detail = get_instance_details_3_1(instance_id)
inst = detail.get("instance") or {}
actual_disk = float(inst.get("disk_space") or 0)

if actual_disk < H1_DISK_GB * 0.9:
    destroy_instance_3_1(instance_id)
    h1_instance_create["create_attempts"][-1]["disk_validation"] = {
        "ok": False,
        "requested_disk": H1_DISK_GB,
        "actual_disk_space": actual_disk,
        "action": "destroyed_and_try_next_offer",
    }
    continue
```

I analogicznie w 3.1.

Dodatkowo spróbowałbym zmienić nazwę/format tworzenia na bardziej zgodny z CLI/API:

```python
create_body = {
    "image": H1_IMAGE_REMOTE,
    "label": H1_INSTANCE_LABEL,
    "disk": float(H1_DISK_GB),
    "runtype": "ssh_direct",
    "target_state": "running",
    "cancel_unavail": True,
    "onstart": H1_ONSTART_CMD,
    "env": " ".join(
        f"-e {k}={shlex.quote(str(v))}"
        for k, v in env_for_offer.items()
    ),
}
```

Albo dla testu utwórz jedną ręcznie przez CLI, bo dokumentacja CLI pokazuje dokładnie użycie `--disk`, np. `--disk 64` lub `--disk 40` ([Vast.ai Documentation][4]):

```bash
vastai create instance 27105714 \
  --image "$H1_IMAGE_REMOTE" \
  --disk 180 \
  --ssh --direct \
  --onstart-cmd "echo test"
```

Potem:

```bash
vastai show instance <NEW_ID> --raw | jq '{disk_space, dph_total, storage_total_cost}'
```

Jeżeli CLI z `--disk 180` da poprawnie `disk_space: 180`, to problem jest w body requestu z notebooka. Jeżeli CLI też da 12.5, to ta oferta/provider nie honoruje większego dysku mimo parametru i trzeba ją odrzucać walidacją po utworzeniu.

[1]: https://docs.vast.ai/api-reference/instances/create-instance "create instance - Vast.ai Documentation – Affordable GPU Cloud Marketplace"
[2]: https://docs.vast.ai/guides/instances/choosing/find-and-rent "Finding & Renting Instances - Vast.ai Documentation – Affordable GPU Cloud Marketplace"
[3]: https://docs.vast.ai/guides/reference/faq/instances "Instances FAQ - Vast.ai Documentation – Affordable GPU Cloud Marketplace"
[4]: https://docs.vast.ai/cli/reference/create-instance "vastai create instance - Vast.ai Documentation – Affordable GPU Cloud Marketplace"
