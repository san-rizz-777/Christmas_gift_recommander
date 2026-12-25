import random
import time

import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer, util

st.set_page_config(page_title="Santa's Gift Finder", page_icon="🎄", layout="wide")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Mountains+of+Christmas:wght@700&display=swap');
h1, h2, h3 { font-family: 'Mountains of Christmas', cursive !important; }
h1 { text-align: center; font-size: 3.2rem !important; }
.stApp::before { content: ""; position: fixed; top: 0; left: 0; right: 0; height: 10px; z-index: 1000000;
  background: repeating-linear-gradient(45deg, #d62839 0 14px, #fff 14px 28px); }
</style>""", unsafe_allow_html=True)

# Continuous snow and two mascots (CSS only)
flakes = "".join(
    f'<span class="flake" style="left:{(i * 37) % 100}%;font-size:{10 + i % 4 * 4}px;'
    f'animation-duration:{8 + i % 7}s;animation-delay:-{(i * 1.3) % 14:.1f}s">❄</span>'
    for i in range(45)
)
mascots = (
    '<div class="mascot santa">🎅<span class="say hi">Ho ho ho!</span>'
    '<span class="say push">That tickles! 🎁</span></div>'
    '<div class="mascot deer">🦌<span class="say hi">Need a lift?</span>'
    '<span class="say push">Wheee! ✨</span></div>'
)
css = """<style>
.parade { display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap;
  font-size: 2.3rem; margin: .5rem 0; }
.elf { position: relative; cursor: pointer; animation: bob 2s ease-in-out infinite; }
.elf:hover { animation: wiggle .5s ease-in-out infinite; }
.elf:active { animation: jump .6s ease-in-out infinite; }
.elf .say { left: 50%; transform: translateX(-50%); }
.elf:hover .say { display: block; }
.burst { position: fixed; top: -40px; color: #fff; pointer-events: none; z-index: 999995;
  opacity: 0; animation: burst 1.3s linear forwards; }
@keyframes burst { 10%, 90% { opacity: 1; } 100% { transform: translateY(110vh) rotate(360deg); opacity: 0; } }
.lights { display: flex; justify-content: space-between; margin-top: 2rem; }
.lights span { animation: twinkle 1.2s ease-in-out infinite; }
@keyframes twinkle { 50% { opacity: .2; transform: scale(.7); } }
.flake { position: fixed; top: -30px; color: #fff; opacity: .8; pointer-events: none; z-index: 999990;
  animation: fall linear infinite; }
@keyframes fall { to { transform: translate(40px, 110vh) rotate(360deg); } }
.mascot { position: fixed; bottom: 12px; font-size: 5rem; line-height: 1; cursor: pointer;
  user-select: none; z-index: 999980; animation: bob 3s ease-in-out infinite; }
.santa { left: 16px; } .deer { right: 16px; }
@keyframes bob { 50% { transform: translateY(-8px); } }
@keyframes wiggle { 25% { transform: rotate(-15deg); } 75% { transform: rotate(15deg); } }
@keyframes jump { 50% { transform: translateY(-60px) rotate(360deg) scale(1.3); } }
.mascot:hover { animation: wiggle .5s ease-in-out infinite; }
.mascot:active { animation: jump .6s ease-in-out infinite; }
.say { display: none; position: absolute; bottom: 110%; white-space: nowrap; font-size: 1rem;
  background: #fff; color: #b3172a; padding: 6px 12px; border-radius: 14px; }
.santa .say { left: 0; } .deer .say { right: 0; }
.mascot:hover .hi, .mascot:active .push { display: block; }
.mascot:active .hi { display: none; }
@media (prefers-reduced-motion: reduce) { .flake, .burst { display: none; } .mascot, .elf, .lights span { animation: none; } }
</style>"""
st.markdown(css + flakes + mascots, unsafe_allow_html=True)


PEOPLE = ["dad who loves gardening", "mom who enjoys cooking new dishes",
          "teenager who plays video games", "friend who reads mystery novels",
          "sister who likes painting and crafts", "colleague who travels often for work",
          "child who loves building things", "husband who loves gadgets",
          "college student moving into a hostel", "cousin who enjoys board games with family"]
IDEAS = ["dad who loves gardening", "friend who is always listening to music",
         "kid who is curious about science and space", "grandmother who likes a cosy evening at home"]
MEDALS = ["🥇", "🥈", "🥉"]


@st.cache_resource  # load and encode only once
def load():
    gifts = pd.read_csv("data/gifts_amazon.csv").fillna("")
    gifts["price"] = pd.to_numeric(gifts["price"], errors="coerce")
    texts = (gifts["description"] + " " + gifts["tags"]).tolist()
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    return gifts, model, model.encode(texts)


gifts, model, vectors = load()
low, high = int(gifts["price"].min()), int(gifts["price"].max())


def reset():
    for key in ["person", "budget", "count", "avoid", "age", "category"]:
        st.session_state.pop(key, None)


def pick(idea):
    st.session_state.person = idea


def save(name, price):
    st.session_state.setdefault("wishlist", {})[name] = price


def surprise():
    others = [p for p in PEOPLE if p != st.session_state.get("person")]
    st.session_state.person = random.choice(others)
    st.session_state.spin = True


def open_present(box):
    gift = gifts.sample(1).iloc[0]
    st.session_state.opened = (box, gift["name"], float(gift["price"]), gift["description"])


CAST = [("🧝", "Toys are wrapped!"), ("⛄", "Stay frosty!"), ("🎄", "So shiny!"),
        ("🤶", "Cocoa, dear?"), ("🐧", "Waddle on!"), ("🦌", "Ready to fly!"),
        ("🧝‍♀️", "Check it twice!"), ("🔔", "Jingle!"), ("🍪", "Eat me!"),
        ("🐻‍❄️", "Brrr!"), ("🛷", "Hop on!"), ("🍭", "So sweet!"), ("🌟", "Make a wish!")]


def parade(cast):
    row = "".join(f'<span class="elf" style="animation-delay:-{i % 5 * 0.4}s">{face}'
                  f'<span class="say">{line}</span></span>' for i, (face, line) in enumerate(cast))
    st.markdown(f'<div class="parade">{row}</div>', unsafe_allow_html=True)


def footer():
    lights = "".join(f'<span style="animation-delay:{i % 4 * 0.3}s">{c}</span>'
                     for i, c in enumerate("🔴🟡🟢🔵" * 6))
    st.markdown(f'<div class="lights">{lights}</div>', unsafe_allow_html=True)
    st.subheader("🎁 Pick a mystery present")
    opened = st.session_state.get("opened")
    for box, column in enumerate(st.columns(6)):
        icon = "🎉" if opened and opened[0] == box else "🎁"
        column.button(icon, key=f"box_{box}", on_click=open_present, args=(box,),
                      use_container_width=True)
    if opened:
        _, name, price, about = opened
        with st.container(border=True):
            st.markdown(f"**You unwrapped: {name}** (₹{price:,.0f})")
            st.write(about)
            st.button("➕ Keep it", key="keep", on_click=save, args=(name, price))
    parade(CAST)
    parade(CAST[::-1])
    st.markdown('<div style="height:130px"></div>', unsafe_allow_html=True)



parade(CAST)
st.title("🎅 Santa's Gift Finder 🎁")
filters, main, side = st.columns([1, 2.4, 1], gap="large")

with side:
    st.subheader("🌟 Quick ideas")
    for idea in IDEAS:
        st.button(idea.capitalize(), key=idea, on_click=pick, args=(idea,), use_container_width=True)
    st.subheader("🧦 My wishlist")
    wishlist = st.session_state.get("wishlist", {})
    if not wishlist:
        st.caption("Add gifts from the results to fill your stocking.")
    else:
        for name, price in wishlist.items():
            st.write(f"🎁 {name}: ₹{price:,.0f}")
        st.markdown(f"**Total: ₹{sum(wishlist.values()):,.0f}**")
        lines = "\n".join(f"{n} - ₹{p:,.0f}" for n, p in wishlist.items())
        st.download_button("📜 Download wishlist", lines, "wishlist.txt")
        st.button("Empty stocking", on_click=st.session_state.pop, args=("wishlist", None))

person = main.text_input("Who is on your list?", key="person", placeholder="mom who enjoys cooking")

left, right = main.columns(2)
left.button("✨ Surprise me", on_click=surprise, use_container_width=True)
right.button("🔄 Reset", on_click=reset, use_container_width=True)

with filters:
    st.subheader("🎄 Filters")
    budget = st.slider("Price range (₹)", low, high, (low, high), key="budget")
    count = st.slider("Number of ideas", 3, 10, 5, key="count")
    avoid = st.text_input("Words to avoid (comma separated)", key="avoid", placeholder="gadget, book")
    picks = {}
    for column, key, label in [("age_group", "age", "Age group"), ("category", "category", "Category")]:
        if column in gifts:
            picks[column] = st.multiselect(label, sorted(gifts[column].astype(str).unique()), key=key)

if not person.strip():
    main.info("Describe someone, or press Surprise me.")
    footer()
    st.stop()

if st.session_state.pop("spin", False):  # slot-machine reveal
    st.markdown("".join(
        f'<span class="burst" style="left:{random.randint(0, 99)}%;font-size:{random.randint(12, 32)}px;'
        f'animation-delay:{random.uniform(0, 0.7):.2f}s">❄</span>' for _ in range(120)
    ), unsafe_allow_html=True)
    reel = main.empty()
    for step in range(14):
        face = random.choice(["🎅", "🦌", "⛄", "🎁", "🔔", "🍪"])
        reel.markdown(f"## {face} {random.choice(PEOPLE)}")
        time.sleep(0.05 + step * 0.012)
    reel.markdown(f"## 🎉 {person}!")
    st.toast("Santa has chosen!", icon="🎅")

scores = util.cos_sim(model.encode(person), vectors)[0].tolist()
results = gifts.assign(score=scores)
results = results[results["price"].between(*budget)]

for column, chosen in picks.items():
    if chosen:
        results = results[results[column].astype(str).isin(chosen)]

text = (results["name"] + " " + results["description"] + " " + results["tags"]).str.lower()
for word in [w.strip().lower() for w in avoid.split(",") if w.strip()]:
    results = results[~text.loc[results.index].str.contains(word, regex=False)]

results = results.nlargest(count, "score")

if results.empty:
    main.warning("Santa's sack is empty for these filters. Widen the price range or remove a filter.")
    footer()
    st.stop()

for rank, (_, gift) in enumerate(results.iterrows()):
    with main.container(border=True):
        st.subheader(f"{MEDALS[rank] if rank < 3 else '🎁'} {gift['name']}")
        st.markdown(f"**₹{gift['price']:,.0f}**")
        st.write(gift["description"])
        st.button("➕ Add to wishlist", key=f"add_{rank}", on_click=save,
                  args=(gift["name"], float(gift["price"])))

footer()