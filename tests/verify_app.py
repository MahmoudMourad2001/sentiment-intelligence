"""Optional integration check: requires both delivered trained model folders."""
from streamlit.testing.v1 import AppTest

def main():
    app=AppTest.from_file('app.py',default_timeout=120).run()
    assert not app.exception and len(app.selectbox[0].options)==2
    for model in ('lstm','distilbert'):
        app.selectbox[0].set_value(model).run()
        app.text_area[0].set_value('I am happy that the delivery arrived and we have enough supplies.').run()
        app.button[0].click().run()
        assert not app.exception and not app.error and len(app.metric)==2
        assert len(app.dataframe)>=1
        print(model,[(x.label,x.value) for x in app.metric])
        app.text_area[0].set_value('').run();app.button[0].click().run()
        assert any('Enter text' in x.value for x in app.warning)
    print('APPTEST_BOTH_MODELS_PASS')
if __name__=='__main__':main()
