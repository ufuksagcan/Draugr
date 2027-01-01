"""Sohbet verisi denetimi: soru-cevap konu uyumu, kartta olan bilgiye "yok" denmesi, tayf türü-sıcaklık çelişkisi,
"Yani/So" ile başlayan yarım cevaplar, iç içe parantez, kart JSON'unda bozuk sayılar.

    python lm/veri_denetimi.py out/sohbet2/train.jsonl
"""
import json,re,collections,sys
f=sys.argv[1]
C=collections.Counter(); ORN=collections.defaultdict(list)
def ekle(k,ex):
    C[k]+=1
    if len(ORN[k])<4: ORN[k].append(ex)
tur=lambda i: 'yildiz' if not i.startswith(('dso:','cmp:','phobetor')) else i.split(':')[0]
ARALIK={'O':(28000,60000),'B':(9500,32000),'A':(7000,11000),'F':(5800,7700),'G':(4900,6200),'K':(3500,5400),'M':(2000,4100)}
BIG=re.compile(r':-?\d{17,}')
KONU={ # soru regex -> cevapta olması gereken regex
 'isik':(r'ışığı (ne zaman|ne kadar)|ışık ne kadar eski|light (leave|set out|been travelling)|old is the light|ışığı ne kadar yolda',r'yola çıktı|left|set out|took|yolda|yıl önce|years ago|ulaşması|to reach'),
 'uzak':(r'ne kadar uzak|uzaklığı|ışık yılı uzakta|how far|distance|light years away|parsec',r'ışık yılı|light year|parsek|parsec|uzaklık|distance|z ≈|z =|kırmızıya|redshift'),
 'kutle':(r'kütle|ağır|massive|mass\b|solar masses|güneş kütlesi',r'kütle|mass|Güneş|Sun'),
 'yas':(r'kaç yaşında|yaşlı|how old is it|\bage\b',r'yaş|old|age|yıl|year'),
 'sicak':(r'sıcak|kelvin|temperature|how hot',r'K\b|Kelvin|sıcaklı|temperature'),
 'takim':(r'takımyıldız|constellation',r'takımyıldız|constellation|Look towards|^In [A-Z]'),
}
KONU={k:(re.compile(a,re.I),re.compile(b,re.I)) for k,(a,b) in KONU.items()}
YAS_SOY=re.compile(r'^(Ne zaman oluştu\?|When did it form\?|ne zaman oluştu\?|when did it form\?|Ne zaman oluştu|When did it form)$')
SOYL=('kart bunu söylemiyor','card doesn\'t say')
N=collections.Counter(); M=collections.Counter()
for l in open(f):
    r=json.loads(l); t=tur(r['id']); N[t]+=1
    k=json.loads(r['kart']); dv=k.get('derived',{})
    if BIG.search(r['kart']): ekle('kart_dev_tamsayi',r['id'])
    if t=='yildiz':
        sp=str(k.get('sp','')); cls=dv.get('cls'); te=dv.get('teff')
        if cls in ARALIK and te:
            lo,hi=ARALIK[cls]
            if not lo<=te<=hi: ekle('tayf_sicaklik_celiski',(r['id'],sp,cls,te,[x for x in k if 'teff' in x]))
    for m in r['mesajlar']:
        q,a=m['soru'],m['cevap']; M[t]+=1
        if re.match(r'(Yani|So) ',a): ekle('cevap_Yani_So_ile_basliyor',(q,a[:80]))
        if a.count('(')>a.count(')') or re.search(r'\([^()]*\([^()]*\)\)',a): ekle('ic_ice_parantez',a[:100])
        if '(?)' in a: ekle('soru_isareti_parantez',a[:100])
        if re.search(r': [^:\n]+: ',a) and t!='yildiz': ekle('cift_ikinokta',a[:100])
        if any(s in a for s in SOYL):
            if YAS_SOY.match(q) and ('age' in k or 'age_yr' in dv): ekle('yanlis_soylemiyor_yas',(r['id'],q))
            if re.search(r'Sonunda ne olacak|in the end',q,re.I) and k.get('t')=='PN': ekle('yanlis_soylemiyor_PN_son',(r['id'],q))
            if re.search(r'keşfetti',q,re.I) and k.get('yr'): ekle('yanlis_soylemiyor_kesif',(r['id'],q))
            if re.search(r'kara delik var',q,re.I) and k.get('sinif')=='kuasar': ekle('yanlis_soylemiyor_kuasar_kd',(r['id'],q))
            continue
        if re.search(r'yok|no |not |doesn|does not|won\'t',a) and len(a)<200:
            for key,konu in (('age',r'yaş(?!am)|\bage\b'),('m','kütle|mass'),('mass','kütle|mass'),('kutle_milyar','kütle|mass')):
                if key in k and re.search(konu,a,re.I) and re.search(konu,q,re.I): ekle('yanlis_yok_'+key,(r['id'],q,a[:80]))
        else:
            for kn,(qr,ar) in KONU.items():
                if qr.search(q) and not ar.search(a): ekle('soru_cevap_uyumsuz_'+kn,(t,q,a[:120]))
print('sohbet',dict(N),'mesaj',dict(M))
for k,v in sorted(C.items()): print(f'{k}: {v}'); [print('   ',x) for x in ORN[k]]
