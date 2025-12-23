from predict import predict_bio

bio = input("Enter a dating bio to analyze: ")
result = predict_bio(bio)
print(f"\n  Label: {result['label'].upper()}")
print(f"  Flag: {result['flag'].upper()} ({result['confidence']*100:.1f}% confidence)")
print(f"  All scores: {', '.join([f'{k}={v*100:.1f}%' for k,v in result['all_scores'].items()])}")