from open_lm.utils.download_model import download_checkpoint

if __name__ == "__main__":
    args = download_checkpoint()
    from open_lm.main import main
    main(args)